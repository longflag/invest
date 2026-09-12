"""
성과 지표 계산

투자자가 실제로 감당해야 하는 것은 수익률이 아니라 '드로다운'이다.
따라서 MDD, Calmar, Ulcer Index 같은 고통 지표를 수익률과 동등하게 다룬다.
"""

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class PerformanceMetrics:
    """전략 성과 요약."""

    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    ulcer_index: float
    best_year: float
    worst_year: float
    positive_months_pct: float
    avg_exposure: float
    annual_turnover: float
    total_cost_drag: float
    n_days: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    returns: pd.Series,
    exposure: pd.Series | None = None,
    turnover: pd.Series | None = None,
    cost: pd.Series | None = None,
    risk_free_rate: float = 0.03,
) -> PerformanceMetrics:
    """일간 순수익률 시계열에서 성과 지표 산출."""
    r = returns.dropna()
    if r.empty:
        # n_days 를 제외한 14개 float 필드를 0 으로 채운다
        return PerformanceMetrics(*([0.0] * 14), n_days=0)

    n_days = len(r)
    years = n_days / TRADING_DAYS

    equity = (1.0 + r).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0

    vol = float(r.std() * np.sqrt(TRADING_DAYS))
    excess = r - risk_free_rate / TRADING_DAYS
    sharpe = float(excess.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0

    downside = r[r < 0]
    dd_std = float(downside.std()) if len(downside) > 1 else 0.0
    sortino = float(excess.mean() / dd_std * np.sqrt(TRADING_DAYS)) if dd_std > 0 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ulcer = float(np.sqrt((drawdown**2).mean()))

    yearly = equity.resample("YE").last().pct_change(fill_method=None).dropna()
    best_year = float(yearly.max()) if not yearly.empty else 0.0
    worst_year = float(yearly.min()) if not yearly.empty else 0.0

    monthly = equity.resample("ME").last().pct_change(fill_method=None).dropna()
    pos_months = float((monthly > 0).mean() * 100) if not monthly.empty else 0.0

    avg_exp = float(exposure.mean()) if exposure is not None and not exposure.empty else 0.0
    ann_turnover = (
        float(turnover.sum() / years) if turnover is not None and years > 0 else 0.0
    )
    cost_drag = float(cost.sum() / years) if cost is not None and years > 0 else 0.0

    return PerformanceMetrics(
        total_return=total_return,
        cagr=cagr,
        volatility=vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        ulcer_index=ulcer,
        best_year=best_year,
        worst_year=worst_year,
        positive_months_pct=pos_months,
        avg_exposure=avg_exp,
        annual_turnover=ann_turnover,
        total_cost_drag=cost_drag,
        n_days=n_days,
    )


def drawdown_series(returns: pd.Series) -> pd.Series:
    """드로다운 시계열."""
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    return equity / equity.cummax() - 1.0


def format_metrics_table(results: dict[str, PerformanceMetrics]) -> str:
    """여러 전략의 지표를 비교 표로 포맷."""
    if not results:
        return "  (결과 없음)"

    header = (
        f"  {'전략':<22s} {'CAGR':>8s} {'변동성':>8s} {'Sharpe':>7s} "
        f"{'Sortino':>8s} {'MDD':>8s} {'Calmar':>7s} {'익스포저':>8s} {'회전율':>8s}"
    )
    sep = "  " + "-" * 100
    lines = [header, sep]

    for name, m in results.items():
        lines.append(
            f"  {name:<22s} {m.cagr:>7.2%} {m.volatility:>8.2%} {m.sharpe:>7.2f} "
            f"{m.sortino:>8.2f} {m.max_drawdown:>8.2%} {m.calmar:>7.2f} "
            f"{m.avg_exposure:>8.2%} {m.annual_turnover:>7.1%}"
        )

    return "\n".join(lines)
