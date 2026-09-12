"""
추세추종 전략군

학술적 근거:
- Moskowitz, Ooi, Pedersen (2012) "Time Series Momentum", JFE
  → 원자재/선물 58종에서 12개월 시계열 모멘텀이 일관되게 유효
- Hurst, Ooi, Pedersen (2017) "A Century of Evidence on Trend-Following"
  → 1880-2016년 137년간 추세추종의 지속적 초과수익 확인

핵심 설계 원칙: 단일 파라미터(예: 200일선)에 의존하지 않고 여러 기간을
앙상블한다. 어떤 기간이 최적인지는 사후적으로만 알 수 있고, 그것을
고르려는 시도 자체가 과최적화(overfitting)이기 때문이다.
"""

import numpy as np
import pandas as pd

from .base import TRADING_DAYS, SizingContext, Strategy, vol_scaled_weights


class TrendEnsemble(Strategy):
    """다중 기간 이동평균 돌파 앙상블 + 변동성 타게팅.

    각 기간별로 '종가 > 이동평균' 여부를 +1/-1로 판정하고 평균낸다.
    4개 기간 중 3개가 상승이면 확신도 0.5, 전부 상승이면 1.0이 된다.
    부분 신호를 허용해 진입/청산이 계단식으로 이뤄지므로 whipsaw가 줄어든다.
    """

    def __init__(
        self,
        lookbacks: tuple[int, ...] = (21, 63, 126, 252),
        name: str = "trend_ensemble",
    ):
        self.lookbacks = tuple(lookbacks)
        self.name = name

    def min_history(self) -> int:
        return max(self.lookbacks) + 1

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        last = prices.iloc[-1]
        votes = []

        for lb in self.lookbacks:
            if len(prices) < lb:
                continue
            sma = prices.tail(lb).mean()
            up = (last > sma).astype(float)
            votes.append(up * 2.0 - 1.0 if ctx.allow_short else up)

        if not votes:
            return pd.Series(0.0, index=prices.columns)

        conviction = pd.concat(votes, axis=1).mean(axis=1)
        return vol_scaled_weights(conviction, prices, ctx)


class TimeSeriesMomentum(Strategy):
    """시계열 모멘텀(TSMOM). 과거 N개월 수익률 부호로 방향 결정.

    Moskowitz et al.(2012)의 원형. 단순하지만 강건하다.
    """

    def __init__(self, lookback: int = TRADING_DAYS, name: str = "tsmom_12m"):
        self.lookback = lookback
        self.name = name

    def min_history(self) -> int:
        return self.lookback + 1

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        if len(prices) <= self.lookback:
            return pd.Series(0.0, index=prices.columns)

        past = prices.iloc[-(self.lookback + 1)]
        total_return = prices.iloc[-1] / past - 1.0

        if ctx.allow_short:
            conviction = np.sign(total_return)
        else:
            conviction = (total_return > 0).astype(float)

        return vol_scaled_weights(pd.Series(conviction, index=prices.columns), prices, ctx)


class MovingAverageCross(Strategy):
    """단순 이중 이동평균 교차. 벤치마크/비교군 용도.

    실전 채택보다는 "앙상블이 단일 파라미터보다 나은가"를
    백테스트로 확인하기 위한 대조군이다.
    """

    def __init__(self, fast: int = 50, slow: int = 200, name: str | None = None):
        self.fast = fast
        self.slow = slow
        self.name = name or f"ma_{fast}_{slow}"

    def min_history(self) -> int:
        return self.slow + 1

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        if len(prices) < self.slow:
            return pd.Series(0.0, index=prices.columns)

        fast_ma = prices.tail(self.fast).mean()
        slow_ma = prices.tail(self.slow).mean()
        up = (fast_ma > slow_ma).astype(float)
        conviction = up * 2.0 - 1.0 if ctx.allow_short else up

        return vol_scaled_weights(conviction, prices, ctx)


class BuyAndHold(Strategy):
    """동일가중 바이앤홀드. 모든 전략이 이겨야 하는 최소 기준선."""

    name = "buy_and_hold"

    def min_history(self) -> int:
        return 2

    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        n = len(prices.columns)
        return pd.Series(ctx.max_gross / n, index=prices.columns)
