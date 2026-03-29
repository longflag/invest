"""
매크로/펀더멘탈 분석 모듈
달러 인덱스, 금리, 인플레이션, 상관관계 등 거시경제 지표 기반 분석
"""

import pandas as pd
import numpy as np
from typing import Optional


def analyze_macro_environment(
    commodity_data: dict[str, pd.DataFrame],
    macro_data: dict[str, pd.DataFrame],
) -> dict:
    """거시경제 환경 종합 분석"""
    results = {}

    # 1. 달러 인덱스 분석
    results["dollar"] = _analyze_dollar(macro_data)

    # 2. 금리 환경 분석
    results["rates"] = _analyze_rates(macro_data)

    # 3. 시장 공포/탐욕 (VIX)
    results["vix"] = _analyze_vix(macro_data)

    # 4. 상관관계 분석
    results["correlations"] = _analyze_correlations(commodity_data, macro_data)

    # 5. 인플레이션 환경
    results["inflation"] = _analyze_inflation_proxy(macro_data)

    # 6. 원자재 간 상대 강도
    results["relative_strength"] = _analyze_relative_strength(commodity_data)

    # 7. 금/은 비율 (Gold/Silver Ratio)
    results["gold_silver_ratio"] = _analyze_gold_silver_ratio(commodity_data)

    # 8. 원유/금 비율
    results["oil_gold_ratio"] = _analyze_oil_gold_ratio(commodity_data)

    # 종합 매크로 점수
    results["macro_score"] = _compute_macro_score(results)

    return results


def _analyze_dollar(macro_data: dict) -> dict:
    """달러 인덱스 분석 - 원자재와 역의 상관관계"""
    df = macro_data.get("US Dollar Index")
    if df is None or df.empty:
        return {"available": False}

    close = df["Close"].astype(float)
    current = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    # 달러 추세
    if current < sma50:
        trend = "약세"
        commodity_impact = "원자재 긍정적 (달러 약세 → 원자재 상승 기대)"
        score = 30
    else:
        trend = "강세"
        commodity_impact = "원자재 부정적 (달러 강세 → 원자재 하락 압력)"
        score = -30

    # 변동률
    if len(close) >= 21:
        monthly_change = ((current - float(close.iloc[-21])) / float(close.iloc[-21])) * 100
    else:
        monthly_change = 0

    return {
        "available": True,
        "current": round(current, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2) if sma200 else None,
        "trend": trend,
        "monthly_change": round(monthly_change, 2),
        "commodity_impact": commodity_impact,
        "score": score,
    }


def _analyze_rates(macro_data: dict) -> dict:
    """금리 환경 분석"""
    df = macro_data.get("US 10Y Treasury")
    if df is None or df.empty:
        return {"available": False}

    close = df["Close"].astype(float)
    current = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])

    if len(close) >= 63:
        quarterly_change = current - float(close.iloc[-63])
    else:
        quarterly_change = 0

    # 금리 하락 = 금에 긍정적 (실질금리 하락)
    if current < sma50:
        trend = "하락 추세"
        gold_impact = "금 긍정적 (금리 하락 → 금 수요 증가)"
        score = 25
    else:
        trend = "상승 추세"
        gold_impact = "금 부정적 (금리 상승 → 금 기회비용 증가)"
        score = -25

    return {
        "available": True,
        "current": round(current, 3),
        "sma50": round(sma50, 3),
        "trend": trend,
        "quarterly_change_bp": round(quarterly_change * 100, 1),
        "gold_impact": gold_impact,
        "score": score,
    }


def _analyze_vix(macro_data: dict) -> dict:
    """VIX (공포지수) 분석"""
    df = macro_data.get("VIX")
    if df is None or df.empty:
        return {"available": False}

    close = df["Close"].astype(float)
    current = float(close.iloc[-1])

    if current >= 30:
        level = "극단적 공포"
        impact = "안전자산(금) 수요 급증 예상"
        gold_score = 40
    elif current >= 20:
        level = "높은 불안"
        impact = "안전자산 선호 증가"
        gold_score = 20
    elif current >= 15:
        level = "보통"
        impact = "시장 안정, 중립적"
        gold_score = 0
    else:
        level = "극단적 낙관"
        impact = "위험자산 선호, 금 수요 감소 가능"
        gold_score = -15

    return {
        "available": True,
        "current": round(current, 2),
        "level": level,
        "impact": impact,
        "gold_score": gold_score,
    }


def _analyze_correlations(
    commodity_data: dict[str, pd.DataFrame],
    macro_data: dict[str, pd.DataFrame],
) -> dict:
    """상관관계 분석"""
    correlations = {}

    # 원자재 간 상관관계
    prices = {}
    for name, df in commodity_data.items():
        prices[name] = df["Close"].astype(float).pct_change().dropna()

    # 달러와 원자재 상관관계
    dollar_df = macro_data.get("US Dollar Index")
    if dollar_df is not None:
        prices["Dollar"] = dollar_df["Close"].astype(float).pct_change().dropna()

    if len(prices) >= 2:
        combined = pd.DataFrame(prices)
        combined = combined.dropna()
        if len(combined) > 20:
            corr_matrix = combined.tail(63).corr()
            correlations["matrix_63d"] = {
                col: {row: round(corr_matrix.loc[row, col], 3)
                      for row in corr_matrix.index if row != col}
                for col in corr_matrix.columns
            }

    return correlations


def _analyze_inflation_proxy(macro_data: dict) -> dict:
    """인플레이션 환경 분석 (TIPS ETF 기반)"""
    df = macro_data.get("TIPS ETF")
    if df is None or df.empty:
        return {"available": False}

    close = df["Close"].astype(float)
    current = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])

    if current > sma50:
        trend = "인플레이션 기대 상승"
        impact = "원자재 전반에 긍정적"
        score = 20
    else:
        trend = "인플레이션 기대 하락"
        impact = "원자재에 중립~부정적"
        score = -10

    return {
        "available": True,
        "trend": trend,
        "impact": impact,
        "score": score,
    }


def _analyze_relative_strength(commodity_data: dict) -> dict:
    """원자재 간 상대 강도 분석"""
    performances = {}
    for name, df in commodity_data.items():
        close = df["Close"].astype(float)
        if len(close) >= 21:
            monthly_ret = ((float(close.iloc[-1]) - float(close.iloc[-21])) / float(close.iloc[-21])) * 100
            performances[name] = round(monthly_ret, 2)

    if not performances:
        return {}

    sorted_perf = dict(sorted(performances.items(), key=lambda x: x[1], reverse=True))
    return {
        "rankings": sorted_perf,
        "strongest": list(sorted_perf.keys())[0] if sorted_perf else None,
        "weakest": list(sorted_perf.keys())[-1] if sorted_perf else None,
    }


def _analyze_gold_silver_ratio(commodity_data: dict) -> dict:
    """금/은 비율 분석"""
    gold_df = commodity_data.get("Gold")
    silver_df = commodity_data.get("Silver")

    if gold_df is None or silver_df is None:
        return {"available": False}

    gold_price = float(gold_df["Close"].astype(float).iloc[-1])
    silver_price = float(silver_df["Close"].astype(float).iloc[-1])

    if silver_price == 0:
        return {"available": False}

    ratio = gold_price / silver_price

    # 역사적 평균은 약 60-70
    if ratio > 90:
        interpretation = "극단적 고평가 - 은이 금 대비 저평가, 은 매수 유리"
        silver_signal = "매수"
    elif ratio > 80:
        interpretation = "높은 비율 - 은이 상대적 저평가"
        silver_signal = "약한 매수"
    elif ratio > 65:
        interpretation = "정상 범위"
        silver_signal = "중립"
    elif ratio > 50:
        interpretation = "낮은 비율 - 금이 상대적 저평가"
        silver_signal = "약한 매도"
    else:
        interpretation = "극단적 저비율 - 은 과열, 금 매수 유리"
        silver_signal = "매도"

    return {
        "available": True,
        "ratio": round(ratio, 2),
        "interpretation": interpretation,
        "silver_signal": silver_signal,
    }


def _analyze_oil_gold_ratio(commodity_data: dict) -> dict:
    """원유/금 비율 분석"""
    gold_df = commodity_data.get("Gold")
    oil_df = commodity_data.get("Crude Oil (WTI)")

    if gold_df is None or oil_df is None:
        return {"available": False}

    gold_price = float(gold_df["Close"].astype(float).iloc[-1])
    oil_price = float(oil_df["Close"].astype(float).iloc[-1])

    if oil_price == 0:
        return {"available": False}

    ratio = gold_price / oil_price

    # 배럴 당 금 가격: 역사적 평균 약 15-25
    if ratio > 30:
        interpretation = "금 고평가 or 원유 저평가 - 원유 매수 유리"
    elif ratio > 20:
        interpretation = "정상 범위 상단"
    elif ratio > 15:
        interpretation = "정상 범위"
    else:
        interpretation = "원유 고평가 or 금 저평가 - 금 매수 유리"

    return {
        "available": True,
        "ratio": round(ratio, 1),
        "barrels_per_oz": f"금 1온스 = 원유 {ratio:.1f}배럴",
        "interpretation": interpretation,
    }


def _compute_macro_score(results: dict) -> dict:
    """매크로 종합 점수"""
    scores = []

    dollar = results.get("dollar", {})
    if dollar.get("available"):
        scores.append(("달러", dollar.get("score", 0)))

    rates = results.get("rates", {})
    if rates.get("available"):
        scores.append(("금리", rates.get("score", 0)))

    vix = results.get("vix", {})
    if vix.get("available"):
        scores.append(("VIX", vix.get("gold_score", 0)))

    inflation = results.get("inflation", {})
    if inflation.get("available"):
        scores.append(("인플레이션", inflation.get("score", 0)))

    if not scores:
        return {"score": 0, "components": [], "interpretation": "데이터 부족"}

    total = sum(s[1] for s in scores) / len(scores)

    if total > 20:
        interpretation = "매크로 환경: 원자재에 매우 유리"
    elif total > 5:
        interpretation = "매크로 환경: 원자재에 다소 유리"
    elif total > -5:
        interpretation = "매크로 환경: 중립"
    elif total > -20:
        interpretation = "매크로 환경: 원자재에 다소 불리"
    else:
        interpretation = "매크로 환경: 원자재에 매우 불리"

    return {
        "score": round(total, 1),
        "components": scores,
        "interpretation": interpretation,
    }
