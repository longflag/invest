"""
워크포워드 검증 (Walk-Forward Analysis)

백테스트가 좋아 보이는 이유의 대부분은 과최적화다. 전체 구간에서
파라미터를 고르고 그 구간 성과를 보고하는 것은 시험 문제를 보고
답을 맞춘 뒤 점수를 자랑하는 것과 같다.

워크포워드는 이 문제를 구조적으로 차단한다:
  구간1(학습) → 구간2(검증) → 구간2 포함 학습 → 구간3(검증) → ...
검증 구간 수익률만 이어붙인 곡선이 '실제로 기대할 수 있는' 성과다.

이 곡선이 나쁘면 그 전략은 쓰지 않는다. 예외는 없다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..strategies.base import Strategy
from .engine import BacktestConfig, BacktestResult, run_backtest
from .metrics import PerformanceMetrics, compute_metrics


@dataclass
class FoldResult:
    """단일 폴드(구간) 결과."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    selected_strategy: str
    train_sharpe: float
    test_sharpe: float
    test_return: float
    test_max_dd: float


@dataclass
class WalkForwardResult:
    """워크포워드 종합 결과."""

    folds: list[FoldResult]
    oos_returns: pd.Series
    oos_metrics: PerformanceMetrics
    selection_counts: dict[str, int]

    def consistency(self) -> float:
        """검증 구간 중 플러스 수익을 낸 비율. 0.5 미만이면 신뢰하기 어렵다."""
        if not self.folds:
            return 0.0
        return sum(1 for f in self.folds if f.test_return > 0) / len(self.folds)


def walk_forward(
    panel: pd.DataFrame,
    candidates: list[Strategy],
    config: BacktestConfig | None = None,
    n_folds: int = 5,
    min_train_years: float = 3.0,
) -> WalkForwardResult:
    """앵커드(확장형) 워크포워드 검증.

    각 폴드에서 학습 구간 Sharpe가 가장 높은 전략을 고르고,
    그 선택을 다음 검증 구간에 그대로 적용한다.
    선택 과정에 검증 구간 정보는 일절 쓰이지 않는다.

    Args:
        panel: 종가 패널
        candidates: 후보 전략 목록
        n_folds: 검증 구간 수
        min_train_years: 최초 학습 구간 최소 길이(년)
    """
    cfg = config or BacktestConfig()
    panel = panel.sort_index()

    min_train_days = int(min_train_years * 252)
    total = len(panel)

    if total < min_train_days + n_folds * 60:
        raise ValueError(
            f"데이터가 부족합니다. 최소 {min_train_days + n_folds * 60}일 필요, "
            f"현재 {total}일. --years 를 늘리거나 n_folds 를 줄이세요."
        )

    test_size = (total - min_train_days) // n_folds
    folds: list[FoldResult] = []
    oos_chunks: list[pd.Series] = []
    selection_counts: dict[str, int] = {}

    for i in range(n_folds):
        train_end_idx = min_train_days + i * test_size
        test_end_idx = min(train_end_idx + test_size, total)
        if test_end_idx <= train_end_idx:
            break

        train = panel.iloc[:train_end_idx]
        # 검증 구간에도 전략이 지표를 계산할 과거가 필요하므로 이력을 덧붙인다.
        warmup = max(s.min_history() for s in candidates) + cfg.sizing.vol_lookback
        test_with_history = panel.iloc[max(0, train_end_idx - warmup) : test_end_idx]
        test_index = panel.index[train_end_idx:test_end_idx]

        # --- 학습 구간에서만 전략 선택
        best_name, best_sharpe, best_strategy = None, -np.inf, None
        for strat in candidates:
            try:
                res = run_backtest(train, strat, cfg)
            except Exception:
                continue
            if res.metrics.sharpe > best_sharpe:
                best_sharpe, best_name, best_strategy = res.metrics.sharpe, strat.name, strat

        if best_strategy is None:
            continue

        # --- 선택된 전략을 검증 구간에 적용
        oos_res = run_backtest(test_with_history, best_strategy, cfg)
        oos_ret = oos_res.returns.reindex(test_index).dropna()
        if oos_ret.empty:
            continue

        oos_chunks.append(oos_ret)
        selection_counts[best_name] = selection_counts.get(best_name, 0) + 1

        fold_metrics = compute_metrics(oos_ret, risk_free_rate=cfg.risk_free_rate)
        folds.append(
            FoldResult(
                fold=i + 1,
                train_start=train.index[0],
                train_end=train.index[-1],
                test_start=test_index[0],
                test_end=test_index[-1],
                selected_strategy=best_name,
                train_sharpe=float(best_sharpe),
                test_sharpe=fold_metrics.sharpe,
                test_return=fold_metrics.total_return,
                test_max_dd=fold_metrics.max_drawdown,
            )
        )

    oos_returns = (
        pd.concat(oos_chunks).sort_index() if oos_chunks else pd.Series(dtype=float)
    )
    oos_metrics = compute_metrics(oos_returns, risk_free_rate=cfg.risk_free_rate)

    return WalkForwardResult(
        folds=folds,
        oos_returns=oos_returns,
        oos_metrics=oos_metrics,
        selection_counts=selection_counts,
    )


def format_walk_forward(result: WalkForwardResult) -> str:
    """워크포워드 결과 리포트."""
    lines = []
    lines.append("  [폴드별 검증 구간(Out-of-Sample) 성과]")
    lines.append(
        f"  {'폴드':<5s} {'검증 시작':<12s} {'검증 종료':<12s} {'선택 전략':<20s} "
        f"{'학습SR':>7s} {'검증SR':>7s} {'수익률':>9s} {'MDD':>9s}"
    )
    lines.append("  " + "-" * 92)

    for f in result.folds:
        lines.append(
            f"  {f.fold:<5d} {f.test_start.date()!s:<12s} {f.test_end.date()!s:<12s} "
            f"{f.selected_strategy:<20s} {f.train_sharpe:>7.2f} {f.test_sharpe:>7.2f} "
            f"{f.test_return:>8.2%} {f.test_max_dd:>8.2%}"
        )

    m = result.oos_metrics
    lines.append("")
    lines.append("  [검증 구간 전체 합산 — 실제로 기대 가능한 성과]")
    lines.append("  " + "-" * 92)
    lines.append(f"    CAGR           : {m.cagr:>8.2%}")
    lines.append(f"    변동성         : {m.volatility:>8.2%}")
    lines.append(f"    Sharpe         : {m.sharpe:>8.2f}")
    lines.append(f"    Sortino        : {m.sortino:>8.2f}")
    lines.append(f"    최대 낙폭(MDD) : {m.max_drawdown:>8.2%}")
    lines.append(f"    Calmar         : {m.calmar:>8.2f}")
    lines.append(f"    플러스 월 비율 : {m.positive_months_pct:>7.1f}%")
    lines.append(f"    폴드 일관성    : {result.consistency():>7.1%}  (폴드 중 플러스 비율)")

    if result.selection_counts:
        picks = ", ".join(f"{k}×{v}" for k, v in result.selection_counts.items())
        lines.append(f"    전략 선택 분포 : {picks}")

    lines.append("")
    verdict = _verdict(result)
    lines.append(f"  판정: {verdict}")

    return "\n".join(lines)


def _verdict(result: WalkForwardResult) -> str:
    """채택 여부에 대한 기계적 판정. 사람의 해석 여지를 줄인다."""
    m = result.oos_metrics
    consistency = result.consistency()

    if m.sharpe >= 0.8 and consistency >= 0.6 and m.max_drawdown > -0.30:
        return "채택 가능 — 검증 구간 성과가 안정적입니다."
    if m.sharpe >= 0.4 and consistency >= 0.5:
        return "조건부 채택 — 비중을 낮춰 운용하고 12개월 후 재검증하세요."
    if m.sharpe > 0:
        return "채택 보류 — 수익은 나지만 위험 대비 보상이 불충분합니다."
    return "기각 — 검증 구간에서 수익을 내지 못했습니다. 이 규칙은 쓰지 마세요."
