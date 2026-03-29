"""
샘플/데모 데이터 생성 모듈
네트워크 접근 불가 시 현실적인 시뮬레이션 데이터 제공
최근 시장 가격 수준을 반영한 합성 데이터 생성
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# 2026년 3월 기준 현실적 가격 수준 (참고용 추정치)
COMMODITY_PROFILES = {
    "Gold": {
        "base_price": 3050.0,
        "volatility": 0.012,
        "trend": 0.0003,
        "volume_base": 180000,
    },
    "Silver": {
        "base_price": 34.5,
        "volatility": 0.018,
        "trend": 0.0002,
        "volume_base": 85000,
    },
    "Copper": {
        "base_price": 4.65,
        "volatility": 0.015,
        "trend": 0.0001,
        "volume_base": 65000,
    },
    "Crude Oil (WTI)": {
        "base_price": 69.0,
        "volatility": 0.020,
        "trend": -0.0001,
        "volume_base": 350000,
    },
    "Brent Oil": {
        "base_price": 73.0,
        "volatility": 0.019,
        "trend": -0.0001,
        "volume_base": 200000,
    },
    "Natural Gas": {
        "base_price": 4.10,
        "volatility": 0.030,
        "trend": 0.0002,
        "volume_base": 120000,
    },
    "Platinum": {
        "base_price": 1010.0,
        "volatility": 0.014,
        "trend": 0.0001,
        "volume_base": 25000,
    },
    "Palladium": {
        "base_price": 970.0,
        "volatility": 0.022,
        "trend": -0.0002,
        "volume_base": 15000,
    },
}

MACRO_PROFILES = {
    "US Dollar Index": {
        "base_price": 104.2,
        "volatility": 0.005,
        "trend": -0.0001,
        "volume_base": 0,
    },
    "US 10Y Treasury": {
        "base_price": 4.25,
        "volatility": 0.008,
        "trend": -0.0001,
        "volume_base": 0,
    },
    "S&P 500": {
        "base_price": 5750.0,
        "volatility": 0.010,
        "trend": 0.0003,
        "volume_base": 3800000000,
    },
    "VIX": {
        "base_price": 18.5,
        "volatility": 0.040,
        "trend": 0.0,
        "volume_base": 0,
    },
    "TIPS ETF": {
        "base_price": 107.0,
        "volatility": 0.004,
        "trend": 0.0001,
        "volume_base": 8000000,
    },
}


def generate_sample_data(
    profile: dict,
    days: int = 504,
    seed: int | None = None,
) -> pd.DataFrame:
    """현실적인 OHLCV 시뮬레이션 데이터 생성 (GBM + 평균 회귀)"""
    if seed is not None:
        np.random.seed(seed)

    base = profile["base_price"]
    vol = profile["volatility"]
    trend = profile["trend"]
    vol_base = profile["volume_base"]

    # 날짜 생성 (주말 제외)
    end_date = datetime(2026, 3, 27)
    dates = []
    d = end_date - timedelta(days=int(days * 1.5))
    while len(dates) < days:
        if d.weekday() < 5:
            dates.append(d)
        d += timedelta(days=1)
    dates = dates[-days:]

    # 가격 시뮬레이션 (GBM with mean reversion)
    prices = np.zeros(days)
    # 시작 가격을 base보다 약간 낮게 (상승 추세 시뮬레이션)
    prices[0] = base * (1 - trend * days * 0.3)

    for i in range(1, days):
        # Mean reversion component
        mean_rev = 0.002 * (base - prices[i - 1]) / base
        # Random walk
        shock = np.random.normal(trend + mean_rev, vol)
        prices[i] = prices[i - 1] * (1 + shock)

    # OHLC 생성
    opens = np.zeros(days)
    highs = np.zeros(days)
    lows = np.zeros(days)
    closes = prices.copy()
    volumes = np.zeros(days)

    for i in range(days):
        intraday_vol = vol * prices[i]
        opens[i] = prices[i] + np.random.normal(0, intraday_vol * 0.3)
        highs[i] = max(opens[i], prices[i]) + abs(np.random.normal(0, intraday_vol * 0.5))
        lows[i] = min(opens[i], prices[i]) - abs(np.random.normal(0, intraday_vol * 0.5))
        volumes[i] = max(1000, vol_base * (1 + np.random.normal(0, 0.3)))

    df = pd.DataFrame({
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": volumes.astype(int),
    }, index=pd.DatetimeIndex(dates))

    return df


def generate_all_sample_commodities(seed: int = 42) -> dict[str, pd.DataFrame]:
    """모든 원자재 샘플 데이터 생성"""
    results = {}
    for i, (name, profile) in enumerate(COMMODITY_PROFILES.items()):
        results[name] = generate_sample_data(profile, days=504, seed=seed + i)
    return results


def generate_all_sample_macro(seed: int = 100) -> dict[str, pd.DataFrame]:
    """모든 매크로 지표 샘플 데이터 생성"""
    results = {}
    for i, (name, profile) in enumerate(MACRO_PROFILES.items()):
        results[name] = generate_sample_data(profile, days=504, seed=seed + i)
    return results
