"""
리밸런싱 일정 관리

'시세를 자주 보지 않는다'를 시스템이 강제하는 부분이다.
리밸런싱 날짜가 아니면 이 시스템은 목표 비중조차 계산하지 않는다.
계산하지 않으면 볼 수 없고, 볼 수 없으면 흔들리지 않는다.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd


@dataclass
class RebalanceSchedule:
    """리밸런싱 일정 판정 결과."""

    is_rebalance_day: bool
    today: date
    next_date: date
    days_until_next: int
    frequency: str
    reason: str


def _month_end_business_day(year: int, month: int) -> date:
    """해당 월의 마지막 영업일(주말 제외)."""
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _last_friday(d: date) -> date:
    """해당 주의 금요일."""
    return d + timedelta(days=(4 - d.weekday()))


def _shift_month(year: int, month: int, offset: int) -> tuple[int, int]:
    """월 오프셋 적용 (연도 경계 처리)."""
    idx = (year * 12 + month - 1) + offset
    return idx // 12, idx % 12 + 1


def _candidate_targets(frequency: str, today: date) -> list[date]:
    """today 주변의 예정일 후보. 직전/현재/다음 주기를 모두 포함한다.

    직전 주기를 포함하는 것이 핵심이다. 월말이 휴일이어서 다음 달 1~2일에
    실행하는 경우, 현재 월만 보면 허용 범위 판정이 불가능하기 때문이다.
    """
    if frequency == "monthly":
        return [
            _month_end_business_day(*_shift_month(today.year, today.month, off))
            for off in (-1, 0, 1)
        ]

    if frequency == "quarterly":
        q_end_month = ((today.month - 1) // 3 + 1) * 3
        return [
            _month_end_business_day(*_shift_month(today.year, q_end_month, off * 3))
            for off in (-1, 0, 1)
        ]

    if frequency == "weekly":
        this_friday = _last_friday(today)
        return [this_friday + timedelta(days=7 * off) for off in (-1, 0, 1)]

    raise ValueError(f"지원하지 않는 주기: {frequency} (monthly/quarterly/weekly)")


def check_schedule(
    frequency: str = "monthly",
    today: date | None = None,
    tolerance_days: int = 3,
) -> RebalanceSchedule:
    """오늘이 리밸런싱 날인지 판정.

    tolerance_days: 휴장일 등으로 정확한 날짜를 놓쳤을 때 허용 범위.
    이 범위를 두는 이유는 '놓쳤으니 다음 달에'가 규칙 이탈로 이어지기 때문이다.
    범위는 주기 경계를 넘어 적용된다 (예: 1월 말을 놓치고 2월 2일에 실행).
    """
    today = today or date.today()
    targets = sorted(set(_candidate_targets(frequency, today)))

    past = [t for t in targets if t <= today]
    future = [t for t in targets if t > today]

    recent = past[-1] if past else None
    upcoming = future[0] if future else None

    delta = (today - recent).days if recent else None
    is_day = delta is not None and 0 <= delta <= tolerance_days

    # 오늘이 정확히 예정일이면 next_date 는 오늘, 아니면 다음 예정일
    next_target = recent if delta == 0 else upcoming
    if next_target is None:
        next_target = recent or today

    if is_day:
        reason = (
            "리밸런싱일입니다."
            if delta == 0
            else f"리밸런싱 예정일({recent})에서 {delta}일 경과 — 허용 범위 내이므로 실행합니다."
        )
    else:
        reason = f"리밸런싱일이 아닙니다. 다음 예정일: {next_target}"

    return RebalanceSchedule(
        is_rebalance_day=is_day,
        today=today,
        next_date=next_target,
        days_until_next=max(0, (next_target - today).days),
        frequency=frequency,
        reason=reason,
    )


def next_n_dates(frequency: str, n: int = 6, start: date | None = None) -> list[date]:
    """향후 N회 리밸런싱 예정일. 달력에 등록해두고 그 외에는 잊으라는 의미."""
    start = start or date.today()
    out: list[date] = []
    cursor = start

    for _ in range(n):
        sched = check_schedule(frequency, today=cursor, tolerance_days=0)
        nxt = sched.next_date
        if out and nxt <= out[-1]:
            nxt = nxt + timedelta(days=1)
            sched = check_schedule(frequency, today=nxt, tolerance_days=0)
            nxt = sched.next_date
        out.append(nxt)
        cursor = nxt + timedelta(days=1)

    return out
