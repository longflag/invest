"""
거래 저널 — 추가 전용(append-only) 감사 기록

자동투자가 실패하는 지점은 거의 항상 '사람이 규칙을 몰래 바꾸는 순간'이다.
하락장에서 손절 기준을 낮추고, 상승장에서 비중 상한을 올린다.
그리고 그렇게 바꿨다는 사실을 잊는다.

이 모듈은 규칙 파일의 해시를 매 실행마다 기록한다. 규칙이 바뀌면
바뀐 사실, 시점, 이전 해시가 영구히 남는다. 기록이 남으면
'이번 한 번만'이 어려워진다. 그게 이 파일의 존재 이유다.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

JOURNAL_DIR = Path("journal")
DECISION_LOG = JOURNAL_DIR / "decisions.jsonl"
RULE_LOG = JOURNAL_DIR / "rule_changes.jsonl"


def config_hash(config: dict) -> str:
    """설정 dict의 결정론적 해시. 키 순서와 무관하게 동일 내용이면 동일 해시."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class Decision:
    """리밸런싱 1회의 의사결정 기록."""

    timestamp: str
    decision_date: str
    rule_hash: str
    strategy: str
    target_weights: dict[str, float]
    prior_weights: dict[str, float]
    orders: list[dict[str, Any]]
    turnover: float
    note: str = ""
    executed: bool = False

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "decision_date": self.decision_date,
            "rule_hash": self.rule_hash,
            "strategy": self.strategy,
            "target_weights": self.target_weights,
            "prior_weights": self.prior_weights,
            "orders": self.orders,
            "turnover": self.turnover,
            "note": self.note,
            "executed": self.executed,
        }


class Journal:
    """추가 전용 저널. 기존 기록은 수정하지 않는다."""

    def __init__(self, directory: Path | str = JOURNAL_DIR):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.decision_log = self.dir / "decisions.jsonl"
        self.rule_log = self.dir / "rule_changes.jsonl"

    # --- 의사결정 기록 -------------------------------------------------

    def record_decision(self, decision: Decision) -> None:
        with self.decision_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")

    def read_decisions(self) -> list[dict]:
        if not self.decision_log.exists():
            return []
        out = []
        with self.decision_log.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def last_decision(self) -> dict | None:
        decisions = self.read_decisions()
        return decisions[-1] if decisions else None

    def current_weights(self) -> dict[str, float]:
        """마지막으로 실행된 결정의 목표 비중 = 현재 보유 비중."""
        for d in reversed(self.read_decisions()):
            if d.get("executed"):
                return d.get("target_weights", {})
        return {}

    # --- 규칙 변경 기록 -------------------------------------------------

    def last_rule_hash(self) -> str | None:
        changes = self.read_rule_changes()
        return changes[-1]["new_hash"] if changes else None

    def read_rule_changes(self) -> list[dict]:
        if not self.rule_log.exists():
            return []
        out = []
        with self.rule_log.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def record_rule_change(
        self,
        old_hash: str | None,
        new_hash: str,
        config: dict,
        reason: str,
        effective_date: str,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "old_hash": old_hash,
            "new_hash": new_hash,
            "reason": reason,
            "effective_date": effective_date,
            "config_snapshot": config,
        }
        with self.rule_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def rule_change_count(self, within_days: int = 365) -> int:
        """최근 N일간 규칙 변경 횟수. 잦으면 그 자체가 경고 신호다."""
        from datetime import timedelta

        cutoff = datetime.now(timezone.utc) - timedelta(days=within_days)
        count = 0
        for c in self.read_rule_changes():
            try:
                ts = datetime.fromisoformat(c["timestamp"])
                if ts >= cutoff:
                    count += 1
            except (ValueError, KeyError):
                continue
        return count


def diff_config(old: dict | None, new: dict, prefix: str = "") -> list[str]:
    """설정 변경 항목을 사람이 읽을 수 있게 나열."""
    if old is None:
        return ["(최초 설정)"]

    changes = []
    keys = set(old.keys()) | set(new.keys())

    for key in sorted(keys):
        path = f"{prefix}{key}"
        o, n = old.get(key), new.get(key)

        if isinstance(o, dict) and isinstance(n, dict):
            changes.extend(diff_config(o, n, prefix=f"{path}."))
        elif o != n:
            if key not in old:
                changes.append(f"  + {path} = {n}")
            elif key not in new:
                changes.append(f"  - {path} (삭제, 이전값 {o})")
            else:
                changes.append(f"  ~ {path}: {o} → {n}")

    return changes
