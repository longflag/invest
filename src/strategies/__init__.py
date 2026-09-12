"""규칙 기반 전략 패키지."""

from .base import SizingContext, Strategy, apply_risk_limits, vol_scaled_weights
from .momentum import BlendedMomentum, DualMomentum, StrategyEnsemble
from .trend import BuyAndHold, MovingAverageCross, TimeSeriesMomentum, TrendEnsemble

__all__ = [
    "Strategy",
    "SizingContext",
    "apply_risk_limits",
    "vol_scaled_weights",
    "TrendEnsemble",
    "TimeSeriesMomentum",
    "MovingAverageCross",
    "BuyAndHold",
    "DualMomentum",
    "BlendedMomentum",
    "StrategyEnsemble",
]


STRATEGY_REGISTRY = {
    "trend_ensemble": TrendEnsemble,
    "tsmom": TimeSeriesMomentum,
    "ma_cross": MovingAverageCross,
    "dual_momentum": DualMomentum,
    "blended_momentum": BlendedMomentum,
    "buy_and_hold": BuyAndHold,
}


def build_strategy(spec: dict) -> Strategy:
    """설정 dict에서 전략 인스턴스 생성.

    예시:
        {"type": "ensemble", "members": [
            {"type": "trend_ensemble", "weight": 0.5},
            {"type": "blended_momentum", "weight": 0.5, "top_n": 3},
        ]}
    """
    stype = spec.get("type")

    if stype == "ensemble":
        members = spec.get("members", [])
        strategies = [build_strategy(m) for m in members]
        weights = [m.get("weight", 1.0) for m in members]
        return StrategyEnsemble(strategies, weights, name=spec.get("name", "ensemble"))

    cls = STRATEGY_REGISTRY.get(stype)
    if cls is None:
        raise ValueError(
            f"알 수 없는 전략 타입: {stype}. 사용 가능: {list(STRATEGY_REGISTRY)} + 'ensemble'"
        )

    kwargs = {k: v for k, v in spec.items() if k not in ("type", "weight")}
    if "lookbacks" in kwargs and isinstance(kwargs["lookbacks"], list):
        kwargs["lookbacks"] = tuple(kwargs["lookbacks"])
    return cls(**kwargs)
