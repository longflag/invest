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


def generate_backtest_series(
    profile: dict,
    days: int = 2520,
    seed: int | None = None,
) -> pd.DataFrame:
    """백테스트용 장기 시계열 생성.

    단순 GBM+평균회귀는 실제 원자재의 통계적 성질과 다르다. 특히
    인위적인 평균회귀는 추세추종을 실제보다 불리하게 보이게 만든다.
    이 함수는 실제 원자재 시장의 세 가지 특성을 재현한다:

      1. 레짐 전환 — 상승/하락/횡보 국면이 수개월~수년 지속
      2. 변동성 군집 — 변동성이 큰 시기가 뭉쳐서 나타남 (GARCH 효과)
      3. 팻테일 — 정규분포보다 극단값이 자주 발생 (Student-t)

    ※ 그럼에도 이것은 합성 데이터다. 여기서 나온 백테스트 성과는
      '코드가 올바르게 동작한다'만 증명하며, 전략의 실제 유효성은
      증명하지 못한다. 실제 판단은 반드시 실데이터로 재검증할 것.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    base = profile["base_price"]
    base_vol = profile["volatility"]
    vol_base = profile["volume_base"]

    # --- 레짐 전환 (Markov): 0=상승, 1=하락, 2=횡보
    # 전이확률을 낮게 잡아 국면이 평균 6~12개월 지속되도록 한다
    regime_drift = np.array([0.0008, -0.0007, 0.00005])
    regime_vol_mult = np.array([0.9, 1.35, 0.65])
    transition = np.array([
        [0.992, 0.004, 0.004],
        [0.005, 0.990, 0.005],
        [0.006, 0.006, 0.988],
    ])

    regimes = np.zeros(days, dtype=int)
    regimes[0] = rng.integers(0, 3)
    for i in range(1, days):
        regimes[i] = rng.choice(3, p=transition[regimes[i - 1]])

    # --- 변동성 군집 (GARCH(1,1) 근사)
    # alpha+beta<1 이어도 Student-t 팻테일과 결합하면 개별 경로가 발산할 수 있다.
    # 실제 선물시장의 일일 가격제한과 같은 역할로 shock/sigma 에 상한을 둔다.
    omega, alpha, beta = base_vol**2 * 0.06, 0.07, 0.87
    sigma_cap = 3.0 * base_vol
    sigma2 = np.full(days, base_vol**2)
    shocks = np.zeros(days)

    for i in range(1, days):
        sigma2[i] = omega + alpha * shocks[i - 1] ** 2 + beta * sigma2[i - 1]
        sigma2[i] = min(sigma2[i], sigma_cap**2)
        # Student-t(6) 표준화 → 초과첨도 약 3. ±4σ 절단으로 발산 피드백 차단.
        t_draw = float(np.clip(rng.standard_t(df=6) / np.sqrt(6 / 4), -4.0, 4.0))
        shocks[i] = np.sqrt(sigma2[i]) * regime_vol_mult[regimes[i]] * t_draw

    # GARCH 클러스터링 '구조'는 유지하되 전체 변동성 '수준'은 목표치에 고정.
    # 절단과 레짐 배수가 실현 변동성을 목표보다 밀어올리는 것을 보정한다.
    realized = shocks.std()
    if realized > 0:
        shocks = shocks * (base_vol / realized)

    log_ret = regime_drift[regimes] + shocks

    # --- 누적 표류 정규화
    # 레짐이 만드는 '국면별 추세'는 살리고, 10년에 걸친 무작위 표류만 제거한다.
    # 전체 평균을 뺀 뒤 목표 총수익을 다시 주입하므로 국면 구조는 보존된다.
    log_ret = log_ret - log_ret.mean()
    total_drift = float(np.log(rng.uniform(0.55, 1.9)))   # 10년 누적 -45%~+90%
    log_ret = log_ret + total_drift / days

    path = np.cumsum(log_ret)
    # 마지막 종가가 base(=현재가 수준)가 되도록 경로 전체를 평행이동
    prices = base * np.exp(path - path[-1])

    # --- 날짜 (주말 제외)
    end_date = datetime(2026, 3, 27)
    dates: list[datetime] = []
    d = end_date - timedelta(days=int(days * 1.5))
    while len(dates) < days:
        if d.weekday() < 5:
            dates.append(d)
        d += timedelta(days=1)
    dates = dates[-days:]

    # --- OHLCV
    intraday = np.sqrt(sigma2) * prices
    opens = prices + rng.normal(0, intraday * 0.3)
    highs = np.maximum(opens, prices) + np.abs(rng.normal(0, intraday * 0.5))
    lows = np.minimum(opens, prices) - np.abs(rng.normal(0, intraday * 0.5))
    lows = np.minimum(lows, np.minimum(opens, prices))
    # 거래량은 변동성과 양의 상관 (실제 시장 특성)
    vol_factor = 1.0 + 2.0 * (np.sqrt(sigma2) / base_vol - 1.0)
    volumes = np.maximum(1000, vol_base * vol_factor * (1 + rng.normal(0, 0.25, days)))

    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": prices,
            "Volume": volumes.astype(int),
        },
        index=pd.DatetimeIndex(dates),
    )


def generate_backtest_universe(seed: int = 7, days: int = 2520) -> dict[str, pd.DataFrame]:
    """백테스트용 원자재 유니버스 (기본 10년)."""
    return {
        name: generate_backtest_series(profile, days=days, seed=seed + i)
        for i, (name, profile) in enumerate(COMMODITY_PROFILES.items())
    }


def generate_all_sample_commodities(seed: int = 42, days: int = 504) -> dict[str, pd.DataFrame]:
    """모든 원자재 샘플 데이터 생성

    Args:
        days: 생성할 거래일 수. 백테스트에는 2500일(약 10년) 이상 권장.
    """
    results = {}
    for i, (name, profile) in enumerate(COMMODITY_PROFILES.items()):
        results[name] = generate_sample_data(profile, days=days, seed=seed + i)
    return results


def generate_all_sample_macro(seed: int = 100, days: int = 504) -> dict[str, pd.DataFrame]:
    """모든 매크로 지표 샘플 데이터 생성"""
    results = {}
    for i, (name, profile) in enumerate(MACRO_PROFILES.items()):
        results[name] = generate_sample_data(profile, days=days, seed=seed + i)
    return results
