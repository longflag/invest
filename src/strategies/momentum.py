"""
모멘텀 전략군 (상대강도 기반)

Antonacci (2014) "Dual Momentum Investing":
- 상대 모멘텀: 자산군 내에서 가장 강한 것을 고른다
- 절대 모멘텀: 그것조차 마이너스면 현금으로 간다
두 필터를 모두 통과해야 보유한다. 하락장 방어의 핵심이 절대 모멘텀이다.
"""

import numpy as np
import pandas as pd

from .base import TRADING_DAYS, SizingContext, Strategy, apply_risk_limits, vol_scaled_weights


class DualMomentum(Strategy):
    """이중 모멘텀: 상대강도 상위 N개 중 절대수익률 양수인 것만 보유.

    나머지는 현금. 원자재는 장기 우상향을 가정할 수 없으므로
    절대 모멘텀 필터가 특히 중요하다.
    """

    def __init__(
        self,
        lookback: int = TRADING_DAYS,
        top_n: int = 3,
        name: str = "dual_momentum",
    ):
        self.lookback = lookback
        self.top_n = top_n
        self.name = name

    def min_history(self) -> int:
        return self.lookback + 1

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        if len(prices) <= self.lookback:
            return pd.Series(0.0, index=prices.columns)

        past = prices.iloc[-(self.lookback + 1)]
        total_return = (prices.iloc[-1] / past - 1.0).dropna()

        # 절대 모멘텀: 수익률이 0 이하면 후보에서 제외 (현금 보유)
        eligible = total_return[total_return > 0]
        if eligible.empty:
            return pd.Series(0.0, index=prices.columns)

        # 상대 모멘텀: 상위 N개 선택
        selected = eligible.nlargest(min(self.top_n, len(eligible))).index

        conviction = pd.Series(0.0, index=prices.columns)
        conviction.loc[selected] = 1.0

        return vol_scaled_weights(conviction, prices, ctx)


class BlendedMomentum(Strategy):
    """다기간 혼합 모멘텀. 1/3/6/12개월 수익률 순위를 평균.

    단일 기간 모멘텀은 특정 시점의 base effect에 취약하다.
    여러 기간의 순위를 평균하면 그 취약성이 완화된다.
    """

    def __init__(
        self,
        lookbacks: tuple[int, ...] = (21, 63, 126, 252),
        top_n: int = 3,
        name: str = "blended_momentum",
    ):
        self.lookbacks = tuple(lookbacks)
        self.top_n = top_n
        self.name = name

    def min_history(self) -> int:
        return max(self.lookbacks) + 1

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        rank_frames = []
        abs_mom = []

        for lb in self.lookbacks:
            if len(prices) <= lb:
                continue
            ret = prices.iloc[-1] / prices.iloc[-(lb + 1)] - 1.0
            rank_frames.append(ret.rank(pct=True))
            abs_mom.append(ret)

        if not rank_frames:
            return pd.Series(0.0, index=prices.columns)

        avg_rank = pd.concat(rank_frames, axis=1).mean(axis=1)
        avg_return = pd.concat(abs_mom, axis=1).mean(axis=1)

        # 절대 모멘텀 필터 통과분만 후보
        eligible = avg_rank[avg_return > 0]
        if eligible.empty:
            return pd.Series(0.0, index=prices.columns)

        selected = eligible.nlargest(min(self.top_n, len(eligible))).index
        conviction = pd.Series(0.0, index=prices.columns)
        conviction.loc[selected] = 1.0

        return vol_scaled_weights(conviction, prices, ctx)


class StrategyEnsemble(Strategy):
    """복수 전략의 목표 비중을 가중 평균.

    전략 하나가 특정 국면에서 무너져도 전체가 무너지지 않게 한다.
    "어떤 전략이 지금 좋은가"를 판단하려는 유혹 자체를 제거하는 장치이기도 하다.
    """

    def __init__(
        self,
        strategies: list[Strategy],
        weights: list[float] | None = None,
        name: str = "ensemble",
    ):
        if not strategies:
            raise ValueError("최소 1개 전략이 필요합니다")
        self.strategies = strategies
        if weights is None:
            weights = [1.0 / len(strategies)] * len(strategies)
        if len(weights) != len(strategies):
            raise ValueError("weights 길이가 strategies와 다릅니다")
        total = sum(weights)
        self.weights = [w / total for w in weights]
        self.name = name

    def min_history(self) -> int:
        return max(s.min_history() for s in self.strategies)

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        combined = pd.Series(0.0, index=prices.columns)
        for strat, w in zip(self.strategies, self.weights):
            combined = combined.add(strat.compute_weights(prices, ctx) * w, fill_value=0.0)
        return apply_risk_limits(combined, ctx)

    def describe(self) -> str:
        parts = [f"{s.name}({w:.0%})" for s, w in zip(self.strategies, self.weights)]
        return f"{self.name} = " + " + ".join(parts)
