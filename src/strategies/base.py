"""
전략 인터페이스 및 공통 유틸리티

모든 전략은 "결정 시점까지의 가격 데이터만" 받아서 목표 비중을 반환한다.
미래 데이터를 볼 수 없는 구조 자체가 lookahead bias를 막는 1차 방어선이다.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class SizingContext:
    """포지션 사이징 제약. 백테스트와 실거래가 동일한 제약을 공유한다."""

    target_vol: float = 0.15          # 자산별 연율 변동성 목표
    max_weight: float = 0.35          # 자산 1개 최대 비중
    max_gross: float = 1.00           # 총 익스포저 상한 (1.0 = 레버리지 없음)
    allow_short: bool = False
    vol_lookback: int = 63            # 변동성 추정 기간 (약 3개월)
    vol_floor: float = 0.05           # 변동성 하한 (저변동성 자산 과대 레버리지 방지)


class Strategy(ABC):
    """전략 베이스 클래스."""

    name: str = "base"

    @abstractmethod
    def compute_weights(self, prices: pd.DataFrame, ctx: SizingContext) -> pd.Series:
        """결정 시점까지의 종가 패널을 받아 목표 비중을 반환.

        Args:
            prices: index=날짜, columns=자산명. 마지막 행이 결정 시점.
            ctx: 사이징 제약.

        Returns:
            자산별 목표 비중 Series. 합계가 아닌 개별 값이 max_weight 이내,
            절대값 합이 max_gross 이내여야 한다.
        """

    def min_history(self) -> int:
        """전략이 신호를 내기 위해 필요한 최소 관측치 수."""
        return TRADING_DAYS + 1

    def describe(self) -> str:
        return self.name


def annualized_vol(prices: pd.DataFrame, lookback: int, floor: float = 0.05) -> pd.Series:
    """직전 lookback 일 기준 연율 변동성."""
    rets = prices.pct_change(fill_method=None)
    vol = rets.tail(lookback).std() * np.sqrt(TRADING_DAYS)
    return vol.fillna(np.inf).clip(lower=floor)


def apply_risk_limits(raw: pd.Series, ctx: SizingContext) -> pd.Series:
    """원시 비중에 사이징 제약을 적용.

    1. 숏 금지 시 음수 절삭
    2. 자산별 상한 클립
    3. 총 익스포저가 상한을 넘으면 비례 축소 (확대는 하지 않음 —
       신호가 약할 때 억지로 풀베팅하지 않는 것이 추세추종의 핵심)
    """
    w = raw.copy().fillna(0.0)
    w = w.replace([np.inf, -np.inf], 0.0)

    if not ctx.allow_short:
        w = w.clip(lower=0.0)

    w = w.clip(lower=-ctx.max_weight, upper=ctx.max_weight)

    gross = w.abs().sum()
    if gross > ctx.max_gross and gross > 0:
        w = w * (ctx.max_gross / gross)

    return w


def vol_scaled_weights(
    conviction: pd.Series,
    prices: pd.DataFrame,
    ctx: SizingContext,
) -> pd.Series:
    """확신도(-1..1)를 변동성 역가중으로 환산해 목표 비중 산출.

    변동성 타게팅은 "감정 배제"의 핵심 장치다. 가격이 급등락할 때
    사람은 포지션을 키우거나 줄이고 싶어지지만, 이 공식은 변동성이
    커지면 자동으로 줄이고 잠잠해지면 자동으로 키운다.
    """
    vol = annualized_vol(prices, ctx.vol_lookback, ctx.vol_floor)
    raw = conviction * (ctx.target_vol / vol)
    return apply_risk_limits(raw, ctx)
