"""
규칙 엔진 — 재량 개입 차단 계층

이 엔진은 단 두 가지만 한다.
  1. 리밸런싱일인지 확인한다. 아니면 아무것도 계산하지 않고 종료한다.
  2. 리밸런싱일이면 규칙대로 목표 비중을 계산하고 주문서를 만든다.

'지금 사야 할 것 같다'는 입력을 받는 경로가 존재하지 않는다.
그것이 이 설계의 전부이자 핵심이다.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ..backtest.engine import BacktestConfig
from ..strategies.base import SizingContext
from ..strategies import build_strategy
from .journal import Decision, Journal, config_hash, diff_config
from .scheduler import check_schedule

DEFAULT_CONFIG_PATH = Path("config/rules.yaml")


class RuleViolation(Exception):
    """규칙 위반 — 실행을 중단시킨다."""


@dataclass
class Order:
    """단일 주문."""

    asset: str
    side: str           # BUY / SELL
    weight_delta: float
    target_weight: float
    current_weight: float
    notional: float

    def to_dict(self) -> dict:
        return {
            "asset": self.asset,
            "side": self.side,
            "weight_delta": round(self.weight_delta, 6),
            "target_weight": round(self.target_weight, 6),
            "current_weight": round(self.current_weight, 6),
            "notional": round(self.notional, 2),
        }


@dataclass
class RebalancePlan:
    """리밸런싱 실행 계획."""

    should_act: bool
    reason: str
    decision_date: date
    next_rebalance: date
    days_until_next: int
    rule_hash: str
    strategy_name: str
    target_weights: dict[str, float]
    current_weights: dict[str, float]
    orders: list[Order] = field(default_factory=list)
    turnover: float = 0.0
    warnings: list[str] = field(default_factory=list)
    cash_weight: float = 0.0


def load_rules(path: Path | str = DEFAULT_CONFIG_PATH) -> dict:
    """규칙 파일 로드."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"규칙 파일이 없습니다: {p}\n"
            "config/rules.yaml 을 만들거나 --config 로 경로를 지정하세요."
        )
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"규칙 파일 형식이 잘못되었습니다: {p}")
    return cfg


def build_backtest_config(rules: dict) -> BacktestConfig:
    """규칙 dict → 백테스트/실거래 공통 설정.

    백테스트와 실거래가 같은 설정 객체를 쓰는 것이 중요하다.
    검증한 것과 실행하는 것이 다르면 검증은 무의미하다.
    """
    risk = rules.get("risk", {})
    exec_cfg = rules.get("execution", {})

    sizing = SizingContext(
        target_vol=risk.get("target_volatility", 0.15),
        max_weight=risk.get("max_weight_per_asset", 0.35),
        max_gross=risk.get("max_gross_exposure", 1.0),
        allow_short=risk.get("allow_short", False),
        vol_lookback=risk.get("volatility_lookback_days", 63),
        vol_floor=risk.get("volatility_floor", 0.05),
    )

    return BacktestConfig(
        initial_capital=rules.get("portfolio", {}).get("capital", 100_000.0),
        rebalance=rules.get("schedule", {}).get("frequency", "monthly"),
        cost_bps=exec_cfg.get("commission_bps", 10.0),
        slippage_bps=exec_cfg.get("slippage_bps", 5.0),
        no_trade_band=exec_cfg.get("no_trade_band", 0.02),
        risk_free_rate=rules.get("portfolio", {}).get("risk_free_rate", 0.03),
        max_drawdown_stop=risk.get("max_drawdown_stop"),
        drawdown_reentry=risk.get("drawdown_reentry", 0.10),
        sizing=sizing,
    )


def _active_rules(
    journal: Journal,
    fallback: dict,
    today: date,
) -> tuple[dict, str, str | None]:
    """오늘 시점에 '발효 중인' 규칙을 찾는다.

    쿨링오프 기간이 지나지 않은 변경은 아직 발효되지 않았으므로,
    가장 최근에 발효일이 도래한 스냅샷을 사용한다.

    Returns:
        (발효 중인 규칙, 그 해시, 대기 중인 변경의 발효일 or None)
    """
    changes = journal.read_rule_changes()
    pending: str | None = None

    for entry in reversed(changes):
        try:
            eff = date.fromisoformat(entry["effective_date"])
        except (ValueError, KeyError):
            continue

        if eff <= today:
            snapshot = entry.get("config_snapshot")
            if snapshot:
                return snapshot, entry["new_hash"], pending
            break
        pending = entry["effective_date"]

    return fallback, config_hash(fallback), pending


def verify_rule_integrity(
    rules: dict,
    journal: Journal,
    confirm_change: bool = False,
    change_reason: str = "",
    today: date | None = None,
) -> tuple[dict, str, list[str]]:
    """규칙 무결성 검사 및 발효 규칙 결정.

    규칙이 바뀌었는데 명시적 승인이 없으면 실행을 중단한다.
    승인하더라도 변경 내역이 영구 기록되며, 쿨링오프 기간 동안은
    실제 계산에 이전 규칙이 사용된다 (경고만 하는 것이 아니라 강제한다).

    Returns:
        (발효 중인 규칙, 그 해시, 경고 목록)
    """
    today = today or date.today()
    current_hash = config_hash(rules)
    prior_hash = journal.last_rule_hash()
    warnings: list[str] = []

    if prior_hash is None:
        journal.record_rule_change(
            old_hash=None,
            new_hash=current_hash,
            config=rules,
            reason="최초 규칙 등록",
            effective_date=today.isoformat(),
        )
        return rules, current_hash, ["최초 규칙을 등록했습니다. 이후 변경은 모두 기록됩니다."]

    if prior_hash != current_hash:
        # --- 파일이 마지막 기록 이후 변경된 경우
        changes = journal.read_rule_changes()
        prior_snapshot = changes[-1].get("config_snapshot") if changes else None
        diff_lines = diff_config(prior_snapshot, rules)

        if not confirm_change:
            raise RuleViolation(
                "규칙 파일이 변경되었습니다. 승인 없이는 실행할 수 없습니다.\n\n"
                f"이전 해시: {prior_hash}\n현재 해시: {current_hash}\n\n"
                "변경 내역:\n" + "\n".join(diff_lines) + "\n\n"
                "이 변경이 의도된 것이라면 사유와 함께 다시 실행하세요:\n"
                '  python auto_invest.py rebalance --confirm-rule-change --reason "변경 사유"\n\n'
                "지금 손실 중이거나 수익 중이라서 바꾸는 것이라면, 그것이 바로\n"
                "이 시스템이 막으려는 행동입니다. 창을 닫고 다음 리밸런싱일에 다시 보세요."
            )

        if not change_reason.strip():
            raise RuleViolation("규칙 변경에는 사유(--reason)가 반드시 필요합니다.")

        cooling = rules.get("governance", {}).get("cooling_off_days", 0)
        effective = today + timedelta(days=cooling) if cooling > 0 else today

        journal.record_rule_change(
            old_hash=prior_hash,
            new_hash=current_hash,
            config=rules,
            reason=change_reason,
            effective_date=effective.isoformat(),
        )

        recent = journal.rule_change_count(within_days=365)
        if recent >= 3:
            warnings.append(
                f"경고: 최근 1년간 규칙을 {recent}회 변경했습니다. "
                "규칙을 자주 바꾸는 것은 규칙이 없는 것과 같습니다."
            )

    # --- 오늘 실제로 발효 중인 규칙을 결정 (쿨링오프 강제)
    active, active_hash, pending = _active_rules(journal, rules, today)

    if pending is not None:
        warnings.append(
            f"규칙 변경이 대기 중입니다. {pending}부터 발효되며, "
            f"오늘은 이전 규칙(해시 {active_hash})으로 계산합니다."
        )

    return active, active_hash, warnings


def plan_rebalance(
    panel: pd.DataFrame,
    rules: dict,
    journal: Journal,
    today: date | None = None,
    force: bool = False,
    confirm_change: bool = False,
    change_reason: str = "",
) -> RebalancePlan:
    """리밸런싱 계획 수립.

    Args:
        panel: 종가 패널 (index=날짜, columns=자산)
        rules: 규칙 dict
        journal: 저널 인스턴스
        force: 리밸런싱일이 아니어도 계산 (점검용. 실거래에는 쓰지 말 것)
    """
    today = today or date.today()

    # 이후 모든 계산은 '발효 중인' 규칙으로 수행한다.
    # 파일에 적힌 내용이 아니라 쿨링오프를 통과한 규칙이 기준이다.
    rules, rule_hash, warnings = verify_rule_integrity(
        rules, journal, confirm_change, change_reason, today=today
    )

    freq = rules.get("schedule", {}).get("frequency", "monthly")
    tolerance = rules.get("schedule", {}).get("tolerance_days", 3)
    sched = check_schedule(freq, today=today, tolerance_days=tolerance)

    current = journal.current_weights()

    if not sched.is_rebalance_day and not force:
        return RebalancePlan(
            should_act=False,
            reason=sched.reason,
            decision_date=today,
            next_rebalance=sched.next_date,
            days_until_next=sched.days_until_next,
            rule_hash=rule_hash,
            strategy_name=rules.get("strategy", {}).get("name", "unknown"),
            target_weights={},
            current_weights=current,
            warnings=warnings,
        )

    if force and not sched.is_rebalance_day:
        warnings.append(
            "강제 실행 모드입니다. 예정일이 아닌 날의 계산 결과를 근거로 "
            "매매하면 이 시스템의 목적이 사라집니다. 참고용으로만 보세요."
        )

    # --- 규칙대로 목표 비중 계산
    strategy = build_strategy(rules["strategy"])
    cfg = build_backtest_config(rules)

    universe = rules.get("portfolio", {}).get("universe")
    if universe:
        missing = [a for a in universe if a not in panel.columns]
        if missing:
            warnings.append(f"유니버스 중 데이터 없는 자산: {', '.join(missing)}")
        panel = panel[[a for a in universe if a in panel.columns]]

    if len(panel) < strategy.min_history():
        raise RuleViolation(
            f"데이터가 부족합니다. 전략 '{strategy.name}' 는 최소 "
            f"{strategy.min_history()}거래일이 필요하지만 {len(panel)}일만 있습니다."
        )

    target = strategy.compute_weights(panel, cfg.sizing)
    target = target.round(4)

    # --- 무거래 밴드 적용 후 주문 생성
    capital = rules.get("portfolio", {}).get("capital", 100_000.0)
    band = cfg.no_trade_band
    orders: list[Order] = []
    final_weights: dict[str, float] = {}

    for asset in target.index:
        tgt = float(target[asset])
        cur = float(current.get(asset, 0.0))
        delta = tgt - cur

        if abs(delta) < band:
            final_weights[asset] = cur      # 밴드 내 → 기존 유지
            continue

        final_weights[asset] = tgt
        if abs(delta) > 1e-9:
            orders.append(
                Order(
                    asset=asset,
                    side="BUY" if delta > 0 else "SELL",
                    weight_delta=delta,
                    target_weight=tgt,
                    current_weight=cur,
                    notional=abs(delta) * capital,
                )
            )

    # 유니버스에서 빠진 보유 종목은 전량 청산
    for asset, cur in current.items():
        if asset not in final_weights and abs(cur) > 1e-9:
            final_weights[asset] = 0.0
            orders.append(
                Order(
                    asset=asset,
                    side="SELL",
                    weight_delta=-cur,
                    target_weight=0.0,
                    current_weight=cur,
                    notional=abs(cur) * capital,
                )
            )

    turnover = sum(abs(o.weight_delta) for o in orders)
    invested = sum(abs(w) for w in final_weights.values())

    reason = sched.reason
    if not orders:
        reason += " 다만 모든 종목이 무거래 밴드 내에 있어 매매할 것이 없습니다."

    return RebalancePlan(
        should_act=True,
        reason=reason,
        decision_date=today,
        next_rebalance=sched.next_date,
        days_until_next=sched.days_until_next,
        rule_hash=rule_hash,
        strategy_name=strategy.describe(),
        target_weights=final_weights,
        current_weights=current,
        orders=orders,
        turnover=turnover,
        warnings=warnings,
        cash_weight=max(0.0, 1.0 - invested),
    )


def commit_plan(plan: RebalancePlan, journal: Journal, executed: bool, note: str = "") -> None:
    """계획을 저널에 기록. executed=True 면 이후 '현재 보유 비중'의 기준이 된다."""
    decision = Decision(
        timestamp=datetime.now(timezone.utc).isoformat(),
        decision_date=plan.decision_date.isoformat(),
        rule_hash=plan.rule_hash,
        strategy=plan.strategy_name,
        target_weights=plan.target_weights,
        prior_weights=plan.current_weights,
        orders=[o.to_dict() for o in plan.orders],
        turnover=plan.turnover,
        note=note,
        executed=executed,
    )
    journal.record_decision(decision)
