"""
거버넌스 계층 검증

이 시스템의 가치는 수익률 계산이 아니라 '사람이 규칙을 우회하지 못하게
막는 것'에 있다. 따라서 그 차단 장치가 실제로 동작하는지가 가장 중요하다.

실행: python tests/test_governance.py
"""

import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.automation.journal import Journal, config_hash, diff_config
from src.automation.rule_engine import RuleViolation, plan_rebalance, verify_rule_integrity
from src.automation.scheduler import check_schedule, next_n_dates


BASE_RULES = {
    "portfolio": {"capital": 100_000, "universe": ["A", "B", "C"]},
    "strategy": {"type": "trend_ensemble", "name": "t"},
    "risk": {
        "target_volatility": 0.15,
        "max_weight_per_asset": 0.30,
        "max_gross_exposure": 1.0,
        "allow_short": False,
    },
    "execution": {"commission_bps": 10, "slippage_bps": 5, "no_trade_band": 0.02},
    "schedule": {"frequency": "monthly", "tolerance_days": 3},
    "governance": {"cooling_off_days": 7},
}


def _panel(n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {c: 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n))) for c in ["A", "B", "C"]},
        index=idx,
    )


def _fresh_journal() -> tuple[Journal, tempfile.TemporaryDirectory]:
    tmp = tempfile.TemporaryDirectory()
    return Journal(tmp.name), tmp


# --------------------------------------------------------------------------

def test_config_hash_is_order_independent():
    """키 순서가 달라도 내용이 같으면 같은 해시여야 한다."""
    a = {"x": 1, "y": {"p": 2, "q": 3}}
    b = {"y": {"q": 3, "p": 2}, "x": 1}
    assert config_hash(a) == config_hash(b), "키 순서가 해시를 바꿈"

    c = {"x": 1, "y": {"p": 2, "q": 4}}
    assert config_hash(a) != config_hash(c), "다른 내용이 같은 해시"
    print("  ✓ 해시: 키 순서 무관, 내용 변경 감지")


def test_unapproved_rule_change_is_blocked():
    """승인 없는 규칙 변경은 실행을 중단시켜야 한다."""
    journal, tmp = _fresh_journal()
    try:
        verify_rule_integrity(BASE_RULES, journal)          # 최초 등록

        changed = {**BASE_RULES, "risk": {**BASE_RULES["risk"], "max_weight_per_asset": 0.50}}
        try:
            verify_rule_integrity(changed, journal)
            raise AssertionError("변경이 차단되지 않음")
        except RuleViolation as e:
            assert "변경" in str(e)
        print("  ✓ 무승인 변경 차단")
    finally:
        tmp.cleanup()


def test_rule_change_requires_reason():
    """승인하더라도 사유가 없으면 거부되어야 한다."""
    journal, tmp = _fresh_journal()
    try:
        verify_rule_integrity(BASE_RULES, journal)
        changed = {**BASE_RULES, "risk": {**BASE_RULES["risk"], "max_weight_per_asset": 0.50}}

        try:
            verify_rule_integrity(changed, journal, confirm_change=True, change_reason="  ")
            raise AssertionError("사유 없는 변경이 통과됨")
        except RuleViolation as e:
            assert "사유" in str(e)
        print("  ✓ 사유 없는 변경 거부")
    finally:
        tmp.cleanup()


def test_cooling_off_is_enforced_not_just_warned():
    """쿨링오프 기간 중에는 '이전 규칙'이 실제 계산에 쓰여야 한다.

    경고만 띄우고 새 규칙으로 계산하면 장치가 없는 것과 같다.
    """
    journal, tmp = _fresh_journal()
    try:
        today = date(2026, 1, 5)
        verify_rule_integrity(BASE_RULES, journal, today=today)

        changed = {**BASE_RULES, "risk": {**BASE_RULES["risk"], "max_weight_per_asset": 0.50}}

        # 변경 당일 → 아직 발효 전이므로 이전 규칙이 반환되어야 한다
        active, active_hash, warns = verify_rule_integrity(
            changed, journal, confirm_change=True, change_reason="테스트", today=today
        )
        assert active["risk"]["max_weight_per_asset"] == 0.30, (
            f"쿨링오프 중인데 새 규칙이 적용됨: {active['risk']['max_weight_per_asset']}"
        )
        assert active_hash == config_hash(BASE_RULES)
        assert any("대기" in w for w in warns)

        # 쿨링오프 경과 후 → 새 규칙이 발효되어야 한다
        after = today + timedelta(days=8)
        active2, hash2, _ = verify_rule_integrity(changed, journal, today=after)
        assert active2["risk"]["max_weight_per_asset"] == 0.50, (
            f"쿨링오프 경과 후에도 구 규칙이 적용됨: {active2['risk']['max_weight_per_asset']}"
        )
        assert hash2 == config_hash(changed)
        print("  ✓ 쿨링오프 강제: 기간 중 구 규칙, 경과 후 신 규칙")
    finally:
        tmp.cleanup()


def test_no_action_outside_rebalance_window():
    """리밸런싱일이 아니면 목표 비중을 계산조차 하지 않아야 한다."""
    journal, tmp = _fresh_journal()
    try:
        # 월중(15일)은 월말 리밸런싱 대상이 아니다
        plan = plan_rebalance(_panel(), BASE_RULES, journal, today=date(2026, 1, 15))
        assert not plan.should_act, "리밸런싱일이 아닌데 실행하려 함"
        assert plan.target_weights == {}, "계산하지 않아야 할 목표 비중이 계산됨"
        assert plan.next_rebalance == date(2026, 1, 30)
        print(f"  ✓ 비리밸런싱일 무동작 (다음 예정 {plan.next_rebalance})")
    finally:
        tmp.cleanup()


def test_acts_on_rebalance_day():
    """리밸런싱일에는 목표 비중과 주문서가 생성되어야 한다."""
    journal, tmp = _fresh_journal()
    try:
        plan = plan_rebalance(_panel(), BASE_RULES, journal, today=date(2026, 1, 30))
        assert plan.should_act, "리밸런싱일인데 실행하지 않음"
        assert plan.target_weights, "목표 비중이 비어 있음"
        total = sum(abs(w) for w in plan.target_weights.values())
        assert total <= 1.0 + 1e-9, f"총 익스포저 초과: {total}"
        for asset, w in plan.target_weights.items():
            assert abs(w) <= 0.30 + 1e-9, f"{asset} 자산 상한 초과: {w}"
        print(f"  ✓ 리밸런싱일 동작: {len(plan.orders)}건 주문, 익스포저 {total:.1%}")
    finally:
        tmp.cleanup()


def test_no_trade_band_suppresses_small_orders():
    """목표와 현재 비중 차이가 밴드 미만이면 주문이 없어야 한다."""
    journal, tmp = _fresh_journal()
    try:
        rebal_day = date(2026, 1, 30)
        panel = _panel()

        first = plan_rebalance(panel, BASE_RULES, journal, today=rebal_day)
        from src.automation.rule_engine import commit_plan

        commit_plan(first, journal, executed=True)

        # 동일 데이터/동일 날짜로 재실행 → 목표가 같으므로 주문이 없어야 한다
        second = plan_rebalance(panel, BASE_RULES, journal, today=rebal_day)
        assert not second.orders, f"변화가 없는데 주문 발생: {second.orders}"
        assert second.turnover == 0.0
        print("  ✓ 무거래 밴드: 변화 없을 때 주문 0건")
    finally:
        tmp.cleanup()


def test_journal_is_append_only():
    """저널 기록이 누적되고 이전 기록이 보존되는지 확인."""
    journal, tmp = _fresh_journal()
    try:
        verify_rule_integrity(BASE_RULES, journal)
        h1 = journal.last_rule_hash()

        c1 = {**BASE_RULES, "risk": {**BASE_RULES["risk"], "max_weight_per_asset": 0.40}}
        verify_rule_integrity(c1, journal, confirm_change=True, change_reason="1차")
        c2 = {**BASE_RULES, "risk": {**BASE_RULES["risk"], "max_weight_per_asset": 0.45}}
        verify_rule_integrity(c2, journal, confirm_change=True, change_reason="2차")

        changes = journal.read_rule_changes()
        assert len(changes) == 3, f"기록이 누락됨: {len(changes)}건"
        assert changes[0]["new_hash"] == h1, "최초 기록이 변경됨"
        assert changes[1]["reason"] == "1차" and changes[2]["reason"] == "2차"
        assert journal.rule_change_count(365) == 3
        print(f"  ✓ 저널 추가전용: {len(changes)}건 누적, 이전 기록 보존")
    finally:
        tmp.cleanup()


def test_diff_reports_changes():
    """변경 내역 diff가 사람이 읽을 수 있게 나오는지 확인."""
    old = {"risk": {"max_weight": 0.3, "vol": 0.15}, "x": 1}
    new = {"risk": {"max_weight": 0.5, "vol": 0.15}, "y": 2}
    lines = diff_config(old, new)
    joined = "\n".join(lines)
    assert "risk.max_weight" in joined and "0.3" in joined and "0.5" in joined
    assert any("x" in ln for ln in lines) and any("y" in ln for ln in lines)
    print(f"  ✓ 변경 diff: {len(lines)}개 항목 검출")


def test_schedule_tolerance_window():
    """휴장 등으로 예정일을 놓쳐도 허용 범위 내면 실행되어야 한다."""
    # 2026-01-30(금)이 1월 말 영업일
    on_time = check_schedule("monthly", today=date(2026, 1, 30), tolerance_days=3)
    assert on_time.is_rebalance_day

    late_ok = check_schedule("monthly", today=date(2026, 2, 2), tolerance_days=3)
    assert late_ok.is_rebalance_day, "허용 범위 내인데 건너뜀"

    too_late = check_schedule("monthly", today=date(2026, 2, 10), tolerance_days=3)
    assert not too_late.is_rebalance_day, "허용 범위를 벗어났는데 실행함"

    upcoming = next_n_dates("monthly", n=4, start=date(2026, 1, 1))
    assert len(upcoming) == 4 and upcoming == sorted(upcoming), "예정일이 정렬되지 않음"
    assert len(set(upcoming)) == 4, "중복된 예정일"
    print(f"  ✓ 일정 허용범위: 정시/지연 실행, 초과 차단. 향후 {upcoming[0]}...")


# --------------------------------------------------------------------------

def main() -> int:
    tests = [
        test_config_hash_is_order_independent,
        test_unapproved_rule_change_is_blocked,
        test_rule_change_requires_reason,
        test_cooling_off_is_enforced_not_just_warned,
        test_no_action_outside_rebalance_window,
        test_acts_on_rebalance_day,
        test_no_trade_band_suppresses_small_orders,
        test_journal_is_append_only,
        test_diff_reports_changes,
        test_schedule_tolerance_window,
    ]

    print("\n거버넌스 계층 검증")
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
