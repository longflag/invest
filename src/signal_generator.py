"""
매매 신호 생성 및 종합 스코어링 시스템
15개 기술 지표 기반 다차원 신호 분석
점수 범위: -100 (강력 매도) ~ +100 (강력 매수)
"""

import pandas as pd
import numpy as np
from typing import Optional


class SignalResult:
    """개별 신호 결과"""
    def __init__(self, name: str, signal: str, score: float, reason: str, weight: float = 1.0):
        self.name = name
        self.signal = signal      # "BUY", "SELL", "NEUTRAL"
        self.score = score        # -100 ~ +100
        self.reason = reason
        self.weight = weight


def generate_signals(indicators: dict, df: pd.DataFrame) -> dict:
    """종합 매매 신호 생성"""
    signals = []

    # 1. 이동평균 크로스오버 분석 (가중치: 높음)
    signals.append(_ma_crossover_signal(indicators))

    # 2. 이동평균 배열 분석
    signals.append(_ma_alignment_signal(indicators))

    # 3. RSI 분석
    signals.append(_rsi_signal(indicators))

    # 4. MACD 분석
    signals.append(_macd_signal(indicators))

    # 5. Bollinger Bands 분석
    signals.append(_bollinger_signal(indicators))

    # 6. Stochastic 분석
    signals.append(_stochastic_signal(indicators))

    # 7. ADX / DI 추세 강도 분석
    signals.append(_adx_signal(indicators))

    # 8. Williams %R 분석
    signals.append(_williams_signal(indicators))

    # 9. CCI 분석
    signals.append(_cci_signal(indicators))

    # 10. Ichimoku Cloud 분석
    signals.append(_ichimoku_signal(indicators))

    # 11. PSAR 분석
    signals.append(_psar_signal(indicators))

    # 12. 거래량 분석 (OBV)
    signals.append(_volume_signal(indicators))

    # 13. 모멘텀 (ROC) 분석
    signals.append(_momentum_signal(indicators))

    # 14. MFI 분석
    signals.append(_mfi_signal(indicators))

    # 15. 가격-이동평균 괴리율 분석
    signals.append(_price_ma_divergence_signal(indicators))

    # None 제거
    signals = [s for s in signals if s is not None]

    # 종합 점수 계산 (가중 평균)
    total_weight = sum(s.weight for s in signals)
    if total_weight > 0:
        composite_score = sum(s.score * s.weight for s in signals) / total_weight
    else:
        composite_score = 0

    # 최종 판정
    if composite_score >= 60:
        final_signal = "강력 매수 (Strong Buy)"
        action = "적극적 매수 진입 권장"
    elif composite_score >= 30:
        final_signal = "매수 (Buy)"
        action = "분할 매수 진입 고려"
    elif composite_score >= 10:
        final_signal = "약한 매수 (Weak Buy)"
        action = "소량 매수 또는 관망 후 추가 확인"
    elif composite_score >= -10:
        final_signal = "중립 (Neutral)"
        action = "관망 - 추세 확인 필요"
    elif composite_score >= -30:
        final_signal = "약한 매도 (Weak Sell)"
        action = "보유분 일부 축소 고려"
    elif composite_score >= -60:
        final_signal = "매도 (Sell)"
        action = "분할 매도 또는 포지션 축소"
    else:
        final_signal = "강력 매도 (Strong Sell)"
        action = "포지션 정리 또는 숏 진입 고려"

    # 신호 일치도 분석
    buy_count = sum(1 for s in signals if s.signal == "BUY")
    sell_count = sum(1 for s in signals if s.signal == "SELL")
    neutral_count = sum(1 for s in signals if s.signal == "NEUTRAL")
    consensus = buy_count / len(signals) * 100 if signals else 0

    # 지지/저항 레벨 계산
    support_resistance = _calculate_support_resistance(indicators, df)

    return {
        "signals": signals,
        "composite_score": round(composite_score, 1),
        "final_signal": final_signal,
        "action": action,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "neutral_count": neutral_count,
        "consensus_pct": round(consensus, 1),
        "support_resistance": support_resistance,
        "volatility": _assess_volatility(indicators),
        "trend_strength": _assess_trend_strength(indicators),
    }


def _ma_crossover_signal(ind: dict) -> Optional[SignalResult]:
    """이동평균 크로스오버"""
    ema20 = ind.get("ema_20")
    ema50 = ind.get("ema_50")
    sma_50 = ind.get("sma_50")
    sma_200 = ind.get("sma_200")

    if ema20 is None or ema50 is None:
        return None

    score = 0
    reasons = []

    # EMA 20/50 크로스
    if ema20 > ema50:
        score += 30
        reasons.append("EMA20 > EMA50 (단기 상승 추세)")
    else:
        score -= 30
        reasons.append("EMA20 < EMA50 (단기 하락 추세)")

    # Golden Cross / Death Cross (SMA 50/200)
    if sma_50 is not None and sma_200 is not None:
        if sma_50 > sma_200:
            score += 40
            reasons.append("골든크로스 (SMA50 > SMA200)")
        else:
            score -= 40
            reasons.append("데드크로스 (SMA50 < SMA200)")

    score = max(-100, min(100, score))
    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("이동평균 크로스오버", signal, score, " / ".join(reasons), weight=1.5)


def _ma_alignment_signal(ind: dict) -> Optional[SignalResult]:
    """이동평균 정배열/역배열"""
    close = ind.get("close")
    sma20 = ind.get("sma_20")
    sma50 = ind.get("sma_50")
    sma100 = ind.get("sma_100")
    sma200 = ind.get("sma_200")

    vals = [v for v in [close, sma20, sma50, sma100, sma200] if v is not None]
    if len(vals) < 3:
        return None

    # 정배열 점수 (가격 > 단기 > 중기 > 장기)
    aligned_score = 0
    pairs = list(zip(vals[:-1], vals[1:]))
    for a, b in pairs:
        if a > b:
            aligned_score += 1
        else:
            aligned_score -= 1

    total_pairs = len(pairs)
    score = (aligned_score / total_pairs) * 80

    if score > 50:
        reason = "완전 정배열 - 강한 상승 추세"
    elif score > 0:
        reason = "부분 정배열 - 상승 전환 중"
    elif score > -50:
        reason = "부분 역배열 - 하락 전환 중"
    else:
        reason = "완전 역배열 - 강한 하락 추세"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("이동평균 배열", signal, score, reason, weight=1.2)


def _rsi_signal(ind: dict) -> Optional[SignalResult]:
    """RSI 분석"""
    rsi = ind.get("rsi_14")
    if rsi is None:
        return None

    if rsi >= 80:
        score = -80
        reason = f"RSI {rsi:.1f} - 극단적 과매수 구간, 하락 반전 임박"
    elif rsi >= 70:
        score = -50
        reason = f"RSI {rsi:.1f} - 과매수 구간, 조정 가능성"
    elif rsi >= 60:
        score = 20
        reason = f"RSI {rsi:.1f} - 강세 구간"
    elif rsi >= 50:
        score = 10
        reason = f"RSI {rsi:.1f} - 중립~약세 전환점"
    elif rsi >= 40:
        score = -10
        reason = f"RSI {rsi:.1f} - 약세 구간"
    elif rsi >= 30:
        score = 30
        reason = f"RSI {rsi:.1f} - 과매도 접근, 반등 가능"
    elif rsi >= 20:
        score = 60
        reason = f"RSI {rsi:.1f} - 과매도 구간, 반등 기대"
    else:
        score = 80
        reason = f"RSI {rsi:.1f} - 극단적 과매도, 강한 반등 기대"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("RSI (14)", signal, score, reason, weight=1.3)


def _macd_signal(ind: dict) -> Optional[SignalResult]:
    """MACD 분석"""
    macd = ind.get("macd")
    signal_line = ind.get("macd_signal")
    hist = ind.get("macd_hist")
    hist_prev = ind.get("macd_hist_prev")

    if macd is None or signal_line is None:
        return None

    score = 0
    reasons = []

    # MACD vs Signal Line
    if macd > signal_line:
        score += 30
        reasons.append("MACD > Signal (매수 신호)")
    else:
        score -= 30
        reasons.append("MACD < Signal (매도 신호)")

    # MACD 제로라인
    if macd > 0:
        score += 15
        reasons.append("MACD > 0 (상승 모멘텀)")
    else:
        score -= 15
        reasons.append("MACD < 0 (하락 모멘텀)")

    # 히스토그램 방향 변화 (가속/감속)
    if hist is not None and hist_prev is not None:
        if hist > hist_prev:
            score += 20
            reasons.append("MACD 히스토그램 증가 (모멘텀 강화)")
        else:
            score -= 20
            reasons.append("MACD 히스토그램 감소 (모멘텀 약화)")

    score = max(-100, min(100, score))
    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("MACD", signal, score, " / ".join(reasons), weight=1.4)


def _bollinger_signal(ind: dict) -> Optional[SignalResult]:
    """Bollinger Bands 분석"""
    close = ind.get("close")
    bb_pct = ind.get("bb_pct")
    bb_width = ind.get("bb_width")

    if bb_pct is None:
        return None

    if bb_pct >= 1.0:
        score = -50
        reason = f"BB%: {bb_pct:.2f} - 상단 밴드 돌파, 과매수 또는 강한 상승"
    elif bb_pct >= 0.8:
        score = -25
        reason = f"BB%: {bb_pct:.2f} - 상단 밴드 접근, 저항 예상"
    elif bb_pct >= 0.5:
        score = 10
        reason = f"BB%: {bb_pct:.2f} - 밴드 중앙 상단"
    elif bb_pct >= 0.2:
        score = 25
        reason = f"BB%: {bb_pct:.2f} - 밴드 중앙 하단, 지지 기대"
    elif bb_pct >= 0.0:
        score = 50
        reason = f"BB%: {bb_pct:.2f} - 하단 밴드 접근, 반등 기대"
    else:
        score = 60
        reason = f"BB%: {bb_pct:.2f} - 하단 밴드 이탈, 과매도 반등 기대"

    # 밴드 수축 (스퀴즈) 감지
    if bb_width is not None and bb_width < 0.05:
        reason += " | 볼린저 스퀴즈 감지 - 큰 변동 임박"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("Bollinger Bands", signal, score, reason, weight=1.0)


def _stochastic_signal(ind: dict) -> Optional[SignalResult]:
    """Stochastic Oscillator 분석"""
    k = ind.get("stoch_k")
    d = ind.get("stoch_d")

    if k is None or d is None:
        return None

    score = 0
    reasons = []

    # 과매수/과매도
    if k >= 80:
        score -= 40
        reasons.append(f"%K={k:.1f} 과매수 구간")
    elif k <= 20:
        score += 40
        reasons.append(f"%K={k:.1f} 과매도 구간")

    # K/D 크로스
    if k > d:
        score += 25
        reasons.append("%K > %D (매수 신호)")
    else:
        score -= 25
        reasons.append("%K < %D (매도 신호)")

    score = max(-100, min(100, score))
    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("Stochastic", signal, score, " / ".join(reasons), weight=1.0)


def _adx_signal(ind: dict) -> Optional[SignalResult]:
    """ADX / DI 추세 강도 분석"""
    adx = ind.get("adx")
    plus_di = ind.get("plus_di")
    minus_di = ind.get("minus_di")

    if adx is None or plus_di is None or minus_di is None:
        return None

    score = 0
    reasons = []

    # 추세 방향
    if plus_di > minus_di:
        base = 30
        reasons.append(f"+DI({plus_di:.1f}) > -DI({minus_di:.1f}) 상승 추세")
    else:
        base = -30
        reasons.append(f"+DI({plus_di:.1f}) < -DI({minus_di:.1f}) 하락 추세")

    # 추세 강도에 따른 확신도 조정
    if adx >= 40:
        score = base * 1.5
        reasons.append(f"ADX={adx:.1f} 매우 강한 추세")
    elif adx >= 25:
        score = base * 1.0
        reasons.append(f"ADX={adx:.1f} 강한 추세")
    elif adx >= 20:
        score = base * 0.5
        reasons.append(f"ADX={adx:.1f} 약한 추세")
    else:
        score = 0
        reasons.append(f"ADX={adx:.1f} 추세 없음 (횡보)")

    score = max(-100, min(100, score))
    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("ADX/DI 추세", signal, score, " / ".join(reasons), weight=1.1)


def _williams_signal(ind: dict) -> Optional[SignalResult]:
    """%R 분석"""
    wr = ind.get("williams_r")
    if wr is None:
        return None

    if wr >= -20:
        score = -50
        reason = f"%R={wr:.1f} 과매수"
    elif wr >= -50:
        score = -10
        reason = f"%R={wr:.1f} 중립~과매수"
    elif wr >= -80:
        score = 10
        reason = f"%R={wr:.1f} 중립~과매도"
    else:
        score = 50
        reason = f"%R={wr:.1f} 과매도"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("Williams %R", signal, score, reason, weight=0.8)


def _cci_signal(ind: dict) -> Optional[SignalResult]:
    """CCI 분석"""
    cci = ind.get("cci")
    if cci is None:
        return None

    if cci >= 200:
        score = -60
        reason = f"CCI={cci:.0f} 극단적 과매수"
    elif cci >= 100:
        score = -30
        reason = f"CCI={cci:.0f} 과매수 구간"
    elif cci >= 0:
        score = 15
        reason = f"CCI={cci:.0f} 상승 구간"
    elif cci >= -100:
        score = -15
        reason = f"CCI={cci:.0f} 하락 구간"
    elif cci >= -200:
        score = 30
        reason = f"CCI={cci:.0f} 과매도 구간"
    else:
        score = 60
        reason = f"CCI={cci:.0f} 극단적 과매도"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("CCI", signal, score, reason, weight=0.9)


def _ichimoku_signal(ind: dict) -> Optional[SignalResult]:
    """Ichimoku Cloud 분석"""
    close = ind.get("close")
    tenkan = ind.get("ichimoku_tenkan")
    kijun = ind.get("ichimoku_kijun")
    senkou_a = ind.get("ichimoku_senkou_a")
    senkou_b = ind.get("ichimoku_senkou_b")

    if close is None or tenkan is None or kijun is None:
        return None

    score = 0
    reasons = []

    # 전환선 vs 기준선
    if tenkan > kijun:
        score += 25
        reasons.append("전환선 > 기준선 (상승)")
    else:
        score -= 25
        reasons.append("전환선 < 기준선 (하락)")

    # 가격 vs 구름
    if senkou_a is not None and senkou_b is not None:
        cloud_top = max(senkou_a, senkou_b)
        cloud_bottom = min(senkou_a, senkou_b)
        if close > cloud_top:
            score += 35
            reasons.append("가격이 구름 위 (강세)")
        elif close < cloud_bottom:
            score -= 35
            reasons.append("가격이 구름 아래 (약세)")
        else:
            reasons.append("가격이 구름 내부 (전환 구간)")

    # 구름 색상 (미래)
    if senkou_a is not None and senkou_b is not None:
        if senkou_a > senkou_b:
            score += 15
            reasons.append("양운 (상승 구름)")
        else:
            score -= 15
            reasons.append("음운 (하락 구름)")

    score = max(-100, min(100, score))
    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("Ichimoku Cloud", signal, score, " / ".join(reasons), weight=1.2)


def _psar_signal(ind: dict) -> Optional[SignalResult]:
    """Parabolic SAR 분석"""
    close = ind.get("close")
    psar = ind.get("psar")

    if close is None or psar is None:
        return None

    if close > psar:
        score = 50
        reason = f"가격({close:.2f}) > PSAR({psar:.2f}) - 상승 추세"
    else:
        score = -50
        reason = f"가격({close:.2f}) < PSAR({psar:.2f}) - 하락 추세"

    signal = "BUY" if score > 0 else "SELL"
    return SignalResult("Parabolic SAR", signal, score, reason, weight=0.9)


def _volume_signal(ind: dict) -> Optional[SignalResult]:
    """거래량 분석 (OBV)"""
    obv = ind.get("obv")
    obv_sma = ind.get("obv_sma")

    if obv is None or obv_sma is None:
        return None

    if obv > obv_sma:
        score = 35
        reason = "OBV > OBV SMA20 - 매수세 우위 (거래량 확인)"
    else:
        score = -35
        reason = "OBV < OBV SMA20 - 매도세 우위 (거래량 이탈)"

    signal = "BUY" if score > 0 else "SELL"
    return SignalResult("OBV 거래량", signal, score, reason, weight=0.8)


def _momentum_signal(ind: dict) -> Optional[SignalResult]:
    """ROC 모멘텀 분석"""
    roc10 = ind.get("roc_10")
    roc21 = ind.get("roc_21")

    if roc10 is None:
        return None

    score = 0
    reasons = []

    if roc10 > 5:
        score += 40
        reasons.append(f"ROC10={roc10:.1f}% 강한 상승 모멘텀")
    elif roc10 > 0:
        score += 15
        reasons.append(f"ROC10={roc10:.1f}% 양의 모멘텀")
    elif roc10 > -5:
        score -= 15
        reasons.append(f"ROC10={roc10:.1f}% 음의 모멘텀")
    else:
        score -= 40
        reasons.append(f"ROC10={roc10:.1f}% 강한 하락 모멘텀")

    if roc21 is not None:
        if roc21 > 0:
            score += 10
            reasons.append(f"ROC21={roc21:.1f}% 중기 상승")
        else:
            score -= 10
            reasons.append(f"ROC21={roc21:.1f}% 중기 하락")

    score = max(-100, min(100, score))
    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("모멘텀 (ROC)", signal, score, " / ".join(reasons), weight=0.9)


def _mfi_signal(ind: dict) -> Optional[SignalResult]:
    """MFI 분석"""
    mfi = ind.get("mfi")
    if mfi is None:
        return None

    if mfi >= 80:
        score = -50
        reason = f"MFI={mfi:.1f} 과매수 (자금 유입 과다)"
    elif mfi >= 60:
        score = 15
        reason = f"MFI={mfi:.1f} 강세 자금 흐름"
    elif mfi >= 40:
        score = 0
        reason = f"MFI={mfi:.1f} 중립 자금 흐름"
    elif mfi >= 20:
        score = 50
        reason = f"MFI={mfi:.1f} 과매도 접근 (반등 기대)"
    else:
        score = 70
        reason = f"MFI={mfi:.1f} 극단적 과매도 (강한 반등 기대)"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("MFI (자금흐름)", signal, score, reason, weight=0.8)


def _price_ma_divergence_signal(ind: dict) -> Optional[SignalResult]:
    """가격-이동평균 괴리율 분석"""
    close = ind.get("close")
    sma200 = ind.get("sma_200")

    if close is None or sma200 is None or sma200 == 0:
        return None

    divergence = ((close - sma200) / sma200) * 100

    if divergence > 20:
        score = -60
        reason = f"200일선 대비 +{divergence:.1f}% 괴리 - 과열, 평균회귀 예상"
    elif divergence > 10:
        score = -20
        reason = f"200일선 대비 +{divergence:.1f}% 괴리 - 고평가 주의"
    elif divergence > 0:
        score = 15
        reason = f"200일선 대비 +{divergence:.1f}% - 상승 추세 유지"
    elif divergence > -10:
        score = 20
        reason = f"200일선 대비 {divergence:.1f}% - 지지 접근"
    elif divergence > -20:
        score = 40
        reason = f"200일선 대비 {divergence:.1f}% 괴리 - 과매도, 반등 기대"
    else:
        score = 60
        reason = f"200일선 대비 {divergence:.1f}% 괴리 - 극단적 과매도"

    signal = "BUY" if score > 10 else ("SELL" if score < -10 else "NEUTRAL")
    return SignalResult("가격-MA200 괴리율", signal, score, reason, weight=0.7)


def _calculate_support_resistance(ind: dict, df: pd.DataFrame) -> dict:
    """지지/저항 레벨 계산"""
    close = ind.get("close")
    if close is None or df.empty:
        return {}

    levels = {}

    # 이동평균 기반 지지/저항
    for key, label in [("sma_20", "SMA20"), ("sma_50", "SMA50"), ("sma_100", "SMA100"), ("sma_200", "SMA200")]:
        val = ind.get(key)
        if val is not None:
            levels[label] = val

    # Bollinger Bands
    bb_upper = ind.get("bb_upper")
    bb_lower = ind.get("bb_lower")
    if bb_upper:
        levels["BB 상단"] = bb_upper
    if bb_lower:
        levels["BB 하단"] = bb_lower

    # Ichimoku
    senkou_a = ind.get("ichimoku_senkou_a")
    senkou_b = ind.get("ichimoku_senkou_b")
    if senkou_a:
        levels["선행스팬A"] = senkou_a
    if senkou_b:
        levels["선행스팬B"] = senkou_b

    # 최근 고가/저가
    recent = df.tail(20)
    levels["20일 고가"] = float(recent["High"].max())
    levels["20일 저가"] = float(recent["Low"].min())

    # 지지선과 저항선 분류
    supports = {k: v for k, v in levels.items() if v < close}
    resistances = {k: v for k, v in levels.items() if v >= close}

    return {
        "supports": dict(sorted(supports.items(), key=lambda x: x[1], reverse=True)),
        "resistances": dict(sorted(resistances.items(), key=lambda x: x[1])),
    }


def _assess_volatility(ind: dict) -> dict:
    """변동성 평가"""
    atr_pct = ind.get("atr_pct")
    bb_width = ind.get("bb_width")

    level = "보통"
    if atr_pct is not None:
        if atr_pct > 3.0:
            level = "매우 높음"
        elif atr_pct > 2.0:
            level = "높음"
        elif atr_pct > 1.0:
            level = "보통"
        else:
            level = "낮음"

    return {
        "level": level,
        "atr_pct": atr_pct,
        "bb_width": bb_width,
    }


def _assess_trend_strength(ind: dict) -> dict:
    """추세 강도 평가"""
    adx = ind.get("adx")

    if adx is None:
        return {"strength": "알 수 없음", "adx": None}

    if adx >= 40:
        strength = "매우 강한 추세"
    elif adx >= 25:
        strength = "강한 추세"
    elif adx >= 20:
        strength = "약한 추세"
    else:
        strength = "추세 없음 (횡보)"

    return {"strength": strength, "adx": round(adx, 1)}
