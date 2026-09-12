"""
백테스트 엔진 정확성 검증

백테스트가 손실을 보고할 때, 그것이 '전략이 나쁘다'인지 '코드가 틀렸다'인지
구분하지 못하면 아무것도 판단할 수 없다. 이 테스트들은 정답을 아는
인공 케이스로 엔진의 정확성을 먼저 확정한다.

실행: python -m pytest tests/ -v   또는   python tests/test_engine.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest.engine import BacktestConfig, run_backtest
from src.backtest.metrics import compute_metrics
from src.strategies.base import SizingContext
from src.strategies.trend import BuyAndHold, TrendEnsemble


# --------------------------------------------------------------------------
# 헬퍼: 정답을 아는 가격 시계열
# --------------------------------------------------------------------------

def _make_panel(series: dict[str, np.ndarray], start: str = "2015-01-01") -> pd.DataFrame:
    n = len(next(iter(series.values())))
    idx = pd.bdate_range(start=start, periods=n)
    return pd.DataFrame(series, index=idx)


def _regime_series(up_days: int, down_days: int, daily: float = 0.0008) -> np.ndarray:
    """전반부 상승, 후반부 하락하는 결정론적 시계열."""
    up = 100.0 * np.exp(np.arange(up_days) * daily)
    down = up[-1] * np.exp(np.arange(1, down_days + 1) * -daily)
    return np.concatenate([up, down])


# --------------------------------------------------------------------------

def test_trend_follows_known_regime():
    """상승 국면에서 롱, 하락 국면에서 현금으로 가는지 확인.

    이것이 실패하면 전략 코드가 틀린 것이다.
    """
    prices = _regime_series(up_days=900, down_days=900)
    panel = _make_panel({"ASSET": prices})

    # 단일 자산 테스트이므로 분산 제약(기본 35%)을 풀어 신호 자체를 본다
    ctx = SizingContext(max_weight=1.0, max_gross=1.0)
    cfg = BacktestConfig(cost_bps=0.0, slippage_bps=0.0, no_trade_band=0.0, sizing=ctx)
    res = run_backtest(panel, TrendEnsemble(), cfg)

    w = res.weights["ASSET"]
    # 상승 국면 후반(워밍업 이후) 평균 비중
    up_exposure = w.iloc[600:880].mean()
    # 하락 국면 후반 평균 비중
    down_exposure = w.iloc[1300:].mean()

    assert up_exposure > 0.5, f"상승 국면 비중이 너무 낮음: {up_exposure:.3f}"
    assert down_exposure < 0.05, f"하락 국면에 포지션이 남아있음: {down_exposure:.3f}"

    bh = run_backtest(panel, BuyAndHold(), cfg)

    assert res.metrics.total_return > bh.metrics.total_return, (
        f"추세추종({res.metrics.total_return:.2%})이 "
        f"바이앤홀드({bh.metrics.total_return:.2%})를 이기지 못함"
    )
    print(
        f"  ✓ 레짐 추종: 상승국면 비중 {up_exposure:.1%}, 하락국면 {down_exposure:.1%}, "
        f"수익 {res.metrics.total_return:.1%} vs B&H {bh.metrics.total_return:.1%}"
    )


def test_no_lookahead_bias():
    """미래 데이터를 바꿔도 과거 결정이 변하지 않아야 한다.

    이것이 실패하면 백테스트 전체가 무효다.
    """
    rng = np.random.default_rng(123)
    base = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, 1500)))

    panel_a = _make_panel({"ASSET": base})

    # 마지막 200일만 완전히 다른 경로로 교체
    altered = base.copy()
    altered[-200:] = altered[-201] * np.exp(np.cumsum(rng.normal(-0.002, 0.03, 200)))
    panel_b = _make_panel({"ASSET": altered})

    cfg = BacktestConfig(cost_bps=0.0, slippage_bps=0.0, no_trade_band=0.0)
    res_a = run_backtest(panel_a, TrendEnsemble(), cfg)
    res_b = run_backtest(panel_b, TrendEnsemble(), cfg)

    # 교체 지점 이전 구간의 비중은 완전히 동일해야 한다
    cut = len(base) - 210
    wa = res_a.weights["ASSET"].iloc[:cut]
    wb = res_b.weights["ASSET"].iloc[:cut]

    max_diff = float((wa - wb).abs().max())
    assert max_diff < 1e-12, f"미래 데이터가 과거 비중에 영향을 줌 (최대차 {max_diff})"
    print(f"  ✓ Lookahead 없음: 과거 구간 비중 최대차 {max_diff:.2e}")


def test_returns_lag_by_one_day():
    """t일에 결정한 비중은 t+1일 수익부터 반영되어야 한다."""
    # 999일 평탄 후 마지막 날 +10% 점프
    prices = np.full(1000, 100.0)
    prices[-1] = 110.0
    panel = _make_panel({"ASSET": prices})

    cfg = BacktestConfig(cost_bps=0.0, slippage_bps=0.0, no_trade_band=0.0)
    res = run_backtest(panel, BuyAndHold(), cfg)

    # 마지막 날 점프는 그 전날까지 보유하던 비중으로 수익에 반영된다
    assert abs(res.returns.iloc[-1] - 0.10) < 1e-9, (
        f"마지막 날 수익이 예상과 다름: {res.returns.iloc[-1]:.6f}"
    )
    print(f"  ✓ 1일 지연 반영: 마지막 날 수익 {res.returns.iloc[-1]:.4%}")


def test_costs_reduce_returns():
    """거래비용이 실제로 수익률을 깎는지 확인."""
    rng = np.random.default_rng(7)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, 1500)))
    panel = _make_panel({"ASSET": prices})

    free = run_backtest(panel, TrendEnsemble(), BacktestConfig(cost_bps=0.0, slippage_bps=0.0))
    costly = run_backtest(panel, TrendEnsemble(), BacktestConfig(cost_bps=50.0, slippage_bps=50.0))

    assert costly.metrics.total_return < free.metrics.total_return, "비용이 수익을 깎지 않음"
    assert costly.metrics.total_cost_drag > 0, "비용 부담이 0으로 집계됨"
    gap = free.metrics.total_return - costly.metrics.total_return
    print(f"  ✓ 비용 반영: 무비용 대비 {gap:.2%} 감소, 연 비용 {costly.metrics.total_cost_drag:.2%}")


def test_risk_limits_respected():
    """자산 상한과 총 익스포저 상한이 지켜지는지 확인."""
    rng = np.random.default_rng(99)
    panel = _make_panel({
        f"A{i}": 100 * np.exp(np.cumsum(rng.normal(0.001, 0.008, 1200)))
        for i in range(5)
    })

    ctx = SizingContext(target_vol=0.40, max_weight=0.20, max_gross=0.80)
    cfg = BacktestConfig(sizing=ctx, cost_bps=0.0, slippage_bps=0.0, no_trade_band=0.0)
    res = run_backtest(panel, TrendEnsemble(), cfg)

    max_single = float(res.weights.abs().max().max())
    max_gross = float(res.weights.abs().sum(axis=1).max())

    assert max_single <= 0.20 + 1e-9, f"자산 상한 위반: {max_single:.4f} > 0.20"
    assert max_gross <= 0.80 + 1e-9, f"총 익스포저 상한 위반: {max_gross:.4f} > 0.80"
    print(f"  ✓ 리스크 한도: 최대 단일비중 {max_single:.1%}, 최대 총익스포저 {max_gross:.1%}")


def test_no_trade_band_reduces_turnover():
    """무거래 밴드가 회전율을 실제로 줄이는지 확인."""
    rng = np.random.default_rng(11)
    panel = _make_panel({
        f"A{i}": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.014, 1500)))
        for i in range(4)
    })

    tight = run_backtest(panel, TrendEnsemble(), BacktestConfig(no_trade_band=0.0))
    wide = run_backtest(panel, TrendEnsemble(), BacktestConfig(no_trade_band=0.10))

    assert wide.metrics.annual_turnover < tight.metrics.annual_turnover, "밴드가 회전율을 줄이지 않음"
    print(
        f"  ✓ 무거래 밴드: 밴드0% 회전율 {tight.metrics.annual_turnover:.0%} → "
        f"밴드10% {wide.metrics.annual_turnover:.0%}"
    )


def test_metrics_against_known_values():
    """지표 계산이 수식과 일치하는지 확인."""
    # 연 10% 복리, 변동성 0인 시계열
    daily = 0.10 / 252
    returns = pd.Series(daily, index=pd.bdate_range("2020-01-01", periods=252))
    m = compute_metrics(returns, risk_free_rate=0.0)

    expected_total = (1 + daily) ** 252 - 1
    assert abs(m.total_return - expected_total) < 1e-9
    assert abs(m.cagr - expected_total) < 1e-6
    assert abs(m.max_drawdown) < 1e-12, "상승만 하는 시계열에 드로다운이 있음"

    # 드로다운이 정확히 -20% 인 케이스
    eq = pd.Series([1.0, 1.0, 0.8, 0.9], index=pd.bdate_range("2020-01-01", periods=4))
    r = eq.pct_change().fillna(0.0)
    m2 = compute_metrics(r, risk_free_rate=0.0)
    assert abs(m2.max_drawdown - (-0.20)) < 1e-9, f"MDD 계산 오류: {m2.max_drawdown}"
    print(f"  ✓ 지표 정확성: CAGR {m.cagr:.4%}, MDD 계산 일치")


def test_empty_returns_handled():
    """빈 입력에서 예외 없이 0 지표를 반환하는지 확인."""
    m = compute_metrics(pd.Series(dtype=float))
    assert m.n_days == 0 and m.cagr == 0.0
    print("  ✓ 빈 입력 처리 정상")


# --------------------------------------------------------------------------

def main() -> int:
    tests = [
        test_trend_follows_known_regime,
        test_no_lookahead_bias,
        test_returns_lag_by_one_day,
        test_costs_reduce_returns,
        test_risk_limits_respected,
        test_no_trade_band_reduces_turnover,
        test_metrics_against_known_values,
        test_empty_returns_handled,
    ]

    print("\n백테스트 엔진 검증")
    print("=" * 70)

    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            print(f"  ✗ {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ {t.__name__}: 예외 {type(e).__name__}: {e}")
            failed += 1

    print("=" * 70)
    if failed:
        print(f"실패 {failed}/{len(tests)}")
        return 1
    print(f"전체 통과 {len(tests)}/{len(tests)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
