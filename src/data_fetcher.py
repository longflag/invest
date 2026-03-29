"""
원자재 가격 데이터 수집 모듈
Gold, Silver, Copper, Crude Oil 등 주요 원자재 데이터를 Yahoo Finance에서 수집
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


# 주요 원자재 티커 심볼
COMMODITY_TICKERS = {
    "Gold": "GC=F",           # Gold Futures
    "Silver": "SI=F",         # Silver Futures
    "Copper": "HG=F",         # Copper Futures
    "Crude Oil (WTI)": "CL=F",  # WTI Crude Oil Futures
    "Brent Oil": "BZ=F",      # Brent Crude Oil Futures
    "Natural Gas": "NG=F",    # Natural Gas Futures
    "Platinum": "PL=F",       # Platinum Futures
    "Palladium": "PA=F",      # Palladium Futures
}

# 관련 매크로 지표 티커
MACRO_TICKERS = {
    "US Dollar Index": "DX-Y.NYB",
    "US 10Y Treasury": "^TNX",
    "S&P 500": "^GSPC",
    "VIX": "^VIX",
    "TIPS ETF": "TIP",
}

# 원자재 ETF (대안 데이터 소스)
COMMODITY_ETFS = {
    "Gold ETF": "GLD",
    "Silver ETF": "SLV",
    "Copper ETF": "CPER",
    "Oil ETF": "USO",
}


def fetch_commodity_data(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
) -> Optional[pd.DataFrame]:
    """단일 원자재 가격 데이터 수집"""
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data.empty:
            return None
        # MultiIndex 컬럼 처리
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data
    except Exception as e:
        print(f"  [오류] {ticker} 데이터 수집 실패: {e}")
        return None


def fetch_all_commodities(period: str = "2y") -> dict[str, pd.DataFrame]:
    """모든 주요 원자재 데이터 수집"""
    results = {}
    for name, ticker in COMMODITY_TICKERS.items():
        data = fetch_commodity_data(ticker, period=period)
        if data is not None and len(data) > 50:
            results[name] = data
        else:
            # ETF 대안 시도
            etf_key = f"{name.split('(')[0].strip()} ETF"
            if etf_key in COMMODITY_ETFS:
                etf_data = fetch_commodity_data(COMMODITY_ETFS[etf_key], period=period)
                if etf_data is not None and len(etf_data) > 50:
                    results[name] = etf_data
                    print(f"  [{name}] ETF 대안 데이터 사용: {COMMODITY_ETFS[etf_key]}")
    return results


def fetch_macro_data(period: str = "2y") -> dict[str, pd.DataFrame]:
    """매크로 지표 데이터 수집"""
    results = {}
    for name, ticker in MACRO_TICKERS.items():
        data = fetch_commodity_data(ticker, period=period)
        if data is not None and len(data) > 20:
            results[name] = data
    return results


def get_latest_prices(commodity_data: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """각 원자재 최신 가격 및 변동 정보"""
    summary = {}
    for name, df in commodity_data.items():
        if df is None or df.empty:
            continue
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        price = float(latest["Close"])
        prev_price = float(prev["Close"])
        change = price - prev_price
        change_pct = (change / prev_price) * 100 if prev_price != 0 else 0

        # 기간별 수익률
        returns = {}
        for label, days in [("1W", 5), ("1M", 21), ("3M", 63), ("6M", 126), ("1Y", 252)]:
            if len(df) > days:
                past_price = float(df.iloc[-days - 1]["Close"])
                returns[label] = ((price - past_price) / past_price) * 100
            else:
                returns[label] = None

        summary[name] = {
            "price": price,
            "change": change,
            "change_pct": change_pct,
            "high_52w": float(df["High"].tail(252).max()) if len(df) >= 252 else float(df["High"].max()),
            "low_52w": float(df["Low"].tail(252).min()) if len(df) >= 252 else float(df["Low"].min()),
            "volume": int(latest["Volume"]) if "Volume" in df.columns and pd.notna(latest["Volume"]) else 0,
            "returns": returns,
        }
    return summary
