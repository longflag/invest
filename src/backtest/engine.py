"""
백테스트 엔진

설계 원칙:
1. Lookahead 금지 — t일 종가로 결정한 비중은 t+1일부터 적용된다.
2. 비용 반영 — 수수료+슬리피지를 회전율에 비례해 차감한다. 비용을 빼면
   대부분의 '좋아 보이는' 전략이 무너진다. 그것을 미리 보는 게 목적이다.
3. 무거래 밴드 — 목표 비중과 현재 비중 차이가 임계 미만이면 거래하지 않는다.
   실거래에서 불필요한 회전을 막는 장치를 백테스트에도 동일 적용한다.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..strategies.base import SizingContext, Strategy
from .metrics import PerformanceMetrics, compute_metrics

REBALANCE_ALIASES = {
    "daily": "D",
    "weekly": "W-FRI",
    "monthly": "ME",
    "quarterly": "QE",
}


@dataclass
class BacktestConfig:
    """백테스트 및 실거래 공통 설정."""

    initial_capital: float = 100_000.0
    rebalance: str = "monthly"
    cost_bps: float = 10.0            # 편도 수수료 (bp)
    slippage_bps: float = 5.0         # 편도 슬리피지 (bp)
    no_trade_band: float = 0.02       # 비중 차이 2%p 미만이면 거래 생략
    risk_free_rate: float = 0.03
    max_drawdown_stop: float | None = None   # 예: 0.25 → 25% 손실 시 전량 청산
    drawdown_reentry: float = 0.10           # 고점 대비 회복폭 기준 재진입
    sizing: SizingContext = field(default_factory=SizingContext)

    def pandas_freq(self) -> str:
        return REBALANCE_ALIASES.get(self.rebalance, self.rebalance)

    def round_trip_cost(self) -> float:
        return (self.cost_bps + self.slippage_bps) / 10_000.0


@dataclass
class BacktestResult:
    """백테스트 결과 묶음."""

    name: str
    returns: pd.Series
    equity: pd.Series
    weights: pd.DataFrame
    exposure: pd.Series
    turnover: pd.Series
    costs: pd.Series
    metrics: PerformanceMetrics
    rebalance_dates: list[pd.Timestamp]


def build_price_panel(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """자산별 OHLCV dict를 종가 패널(DataFrame)로 변환."""
    closes = {}
    for name, df in data.items():
        if df is None or df.empty or "Close" not in df.columns:
            continue
        closes[name] = df["Close"].astype(float)

    panel = pd.DataFrame(closes).sort_index()
    # 거래일이 다른 자산 간 정렬: 전일 종가로 채우되 시작 전 결측은 유지
    panel = panel.ffill()
    return panel.dropna(how="all")


def _rebalance_dates(index: pd.DatetimeIndex, freq: str, warmup: int) -> list[pd.Timestamp]:
    """리밸런싱 날짜 목록. warmup 이후의 각 주기 마지막 거래일."""
    if len(index) <= warmup:
        return []

    usable = index[warmup:]
    if freq == "D":
        return list(usable)

    marks = pd.Series(1, index=usable).resample(freq).last().dropna().index
    # resample 결과는 달력상 말일이므로 실제 거래일로 스냅
    dates = []
    for m in marks:
        candidates = usable[usable <= m]
        if len(candidates) > 0:
            dates.append(candidates[-1])
    return sorted(set(dates))


def run_backtest(
    panel: pd.DataFrame,
    strategy: Strategy,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """단일 전략 백테스트 실행."""
    cfg = config or BacktestConfig()
    panel = panel.sort_index()
    rets = panel.pct_change(fill_method=None).fillna(0.0)

    warmup = max(strategy.min_history(), cfg.sizing.vol_lookback) + 1
    rebal = _rebalance_dates(panel.index, cfg.pandas_freq(), warmup)
    rebal_set = set(rebal)

    assets = list(panel.columns)
    held = pd.Series(0.0, index=assets)      # 현재 보유 비중
    target = pd.Series(0.0, index=assets)    # 최신 목표 비중

    dates = list(panel.index)
    weight_rows: list[pd.Series] = []
    net_returns: list[float] = []
    turnovers: list[float] = []
    cost_rows: list[float] = []
    exposures: list[float] = []

    equity_val = 1.0
    peak = 1.0
    halted = False
    cost_rate = cfg.round_trip_cost()

    for date in dates:
        # --- 1) 오늘의 수익: 어제 마감 시점에 보유하던 비중으로 계산 (lookahead 차단)
        day_ret = float((held * rets.loc[date]).sum())

        # --- 2) 오늘 종가 기준으로 리밸런싱 결정 → 내일부터 적용
        turnover_today = 0.0
        cost_today = 0.0

        if date in rebal_set:
            history = panel.loc[:date]

            if cfg.max_drawdown_stop is not None:
                dd = equity_val / peak - 1.0
                if dd <= -cfg.max_drawdown_stop:
                    halted = True
                elif halted and dd >= -cfg.drawdown_reentry:
                    halted = False

            target = (
                pd.Series(0.0, index=assets)
                if halted
                else strategy.compute_weights(history, cfg.sizing).reindex(assets).fillna(0.0)
            )

            # 무거래 밴드: 차이가 작은 종목은 기존 비중 유지
            delta = (target - held).abs()
            new_held = held.where(delta < cfg.no_trade_band, target)

            turnover_today = float((new_held - held).abs().sum())
            cost_today = turnover_today * cost_rate
            held = new_held

        equity_val *= 1.0 + day_ret - cost_today
        peak = max(peak, equity_val)

        net_returns.append(day_ret - cost_today)
        turnovers.append(turnover_today)
        cost_rows.append(cost_today)
        exposures.append(float(held.abs().sum()))
        weight_rows.append(held.copy())

    idx = pd.DatetimeIndex(dates)
    returns = pd.Series(net_returns, index=idx, name=strategy.name)
    weights = pd.DataFrame(weight_rows, index=idx)
    exposure = pd.Series(exposures, index=idx)
    turnover = pd.Series(turnovers, index=idx)
    costs = pd.Series(cost_rows, index=idx)
    equity = (1.0 + returns).cumprod() * cfg.initial_capital

    metrics = compute_metrics(
        returns,
        exposure=exposure,
        turnover=turnover,
        cost=costs,
        risk_free_rate=cfg.risk_free_rate,
    )

    return BacktestResult(
        name=strategy.name,
        returns=returns,
        equity=equity,
        weights=weights,
        exposure=exposure,
        turnover=turnover,
        costs=costs,
        metrics=metrics,
        rebalance_dates=rebal,
    )


def compare_strategies(
    panel: pd.DataFrame,
    strategies: list[Strategy],
    config: BacktestConfig | None = None,
) -> dict[str, BacktestResult]:
    """여러 전략을 동일 조건에서 백테스트."""
    return {s.name: run_backtest(panel, s, config) for s in strategies}
