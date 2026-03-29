"""
투자 리포트 생성 모듈
종합 분석 결과를 한국어로 가독성 높게 출력
"""

from datetime import datetime
from typing import Optional


def generate_full_report(
    commodity_name: str,
    price_info: dict,
    indicators: dict,
    signal_result: dict,
    macro_result: dict,
) -> str:
    """원자재별 종합 분석 리포트 생성"""
    lines = []
    divider = "=" * 78
    sub_divider = "-" * 78

    # 헤더
    lines.append("")
    lines.append(divider)
    lines.append(f"  {commodity_name} 종합 투자 분석 리포트")
    lines.append(f"  분석 일시: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(divider)

    # 1. 가격 현황
    lines.append("")
    lines.append("[ 1. 가격 현황 ]")
    lines.append(sub_divider)
    if price_info:
        lines.append(f"  현재가: ${price_info['price']:,.2f}")
        change_sign = "+" if price_info['change'] >= 0 else ""
        lines.append(f"  전일 대비: {change_sign}{price_info['change']:.2f} ({change_sign}{price_info['change_pct']:.2f}%)")
        lines.append(f"  52주 고가: ${price_info['high_52w']:,.2f}")
        lines.append(f"  52주 저가: ${price_info['low_52w']:,.2f}")

        # 52주 범위 내 위치
        range_52w = price_info['high_52w'] - price_info['low_52w']
        if range_52w > 0:
            position = ((price_info['price'] - price_info['low_52w']) / range_52w) * 100
            lines.append(f"  52주 범위 위치: {position:.1f}%")

        lines.append("")
        lines.append("  기간별 수익률:")
        for period, ret in price_info.get('returns', {}).items():
            if ret is not None:
                sign = "+" if ret >= 0 else ""
                lines.append(f"    {period:>4s}: {sign}{ret:.2f}%")

    # 2. 종합 판정
    lines.append("")
    lines.append("[ 2. 종합 매매 신호 ]")
    lines.append(sub_divider)
    score = signal_result.get("composite_score", 0)
    lines.append(f"  종합 점수: {score:+.1f} / 100")
    lines.append(f"  최종 판정: {signal_result.get('final_signal', 'N/A')}")
    lines.append(f"  추천 행동: {signal_result.get('action', 'N/A')}")
    lines.append("")
    lines.append(f"  신호 일치도: 매수 {signal_result.get('buy_count', 0)}개 / "
                 f"매도 {signal_result.get('sell_count', 0)}개 / "
                 f"중립 {signal_result.get('neutral_count', 0)}개")

    # 점수 게이지
    lines.append("")
    lines.append(_draw_score_gauge(score))

    # 3. 개별 지표 신호
    lines.append("")
    lines.append("[ 3. 개별 기술 지표 신호 ]")
    lines.append(sub_divider)
    lines.append(f"  {'지표':<22s} {'신호':<10s} {'점수':>6s}  {'근거'}")
    lines.append(f"  {'-'*22} {'-'*10} {'-'*6}  {'-'*35}")

    for sig in signal_result.get("signals", []):
        signal_text = _signal_to_korean(sig.signal)
        lines.append(f"  {sig.name:<22s} {signal_text:<10s} {sig.score:>+6.1f}  {sig.reason}")

    # 4. 주요 기술 지표값
    lines.append("")
    lines.append("[ 4. 핵심 기술 지표 현황 ]")
    lines.append(sub_divider)
    _append_indicator_values(lines, indicators)

    # 5. 추세 및 변동성
    lines.append("")
    lines.append("[ 5. 추세 강도 및 변동성 ]")
    lines.append(sub_divider)
    trend = signal_result.get("trend_strength", {})
    vol = signal_result.get("volatility", {})
    lines.append(f"  추세 강도: {trend.get('strength', 'N/A')} (ADX: {trend.get('adx', 'N/A')})")
    lines.append(f"  변동성: {vol.get('level', 'N/A')} (ATR%: {vol.get('atr_pct', 0):.2f}%)" if vol.get('atr_pct') else f"  변동성: {vol.get('level', 'N/A')}")

    # 6. 지지/저항 레벨
    lines.append("")
    lines.append("[ 6. 주요 지지/저항 레벨 ]")
    lines.append(sub_divider)
    sr = signal_result.get("support_resistance", {})
    resistances = sr.get("resistances", {})
    supports = sr.get("supports", {})

    if resistances:
        lines.append("  저항선 (위쪽):")
        for name, val in list(resistances.items())[:5]:
            lines.append(f"    {name:<15s}: ${val:,.2f}")
    lines.append(f"  >>> 현재가: ${indicators.get('close', 0):,.2f} <<<")
    if supports:
        lines.append("  지지선 (아래쪽):")
        for name, val in list(supports.items())[:5]:
            lines.append(f"    {name:<15s}: ${val:,.2f}")

    # 7. 리스크 관리 제안
    lines.append("")
    lines.append("[ 7. 리스크 관리 제안 ]")
    lines.append(sub_divider)
    _append_risk_management(lines, indicators, signal_result)

    lines.append("")
    lines.append(divider)
    return "\n".join(lines)


def generate_macro_report(macro_result: dict) -> str:
    """매크로 환경 리포트"""
    lines = []
    divider = "=" * 78
    sub_divider = "-" * 78

    lines.append("")
    lines.append(divider)
    lines.append("  거시경제 환경 분석")
    lines.append(divider)

    # 달러
    dollar = macro_result.get("dollar", {})
    if dollar.get("available"):
        lines.append("")
        lines.append("  [달러 인덱스]")
        lines.append(f"    현재: {dollar['current']} / SMA50: {dollar['sma50']}")
        lines.append(f"    추세: {dollar['trend']} (월간 변동: {dollar['monthly_change']:+.2f}%)")
        lines.append(f"    영향: {dollar['commodity_impact']}")

    # 금리
    rates = macro_result.get("rates", {})
    if rates.get("available"):
        lines.append("")
        lines.append("  [미국 10년 국채 금리]")
        lines.append(f"    현재: {rates['current']}% / SMA50: {rates['sma50']}%")
        lines.append(f"    추세: {rates['trend']} (분기 변동: {rates['quarterly_change_bp']:+.1f}bp)")
        lines.append(f"    영향: {rates['gold_impact']}")

    # VIX
    vix = macro_result.get("vix", {})
    if vix.get("available"):
        lines.append("")
        lines.append("  [VIX 공포지수]")
        lines.append(f"    현재: {vix['current']}")
        lines.append(f"    수준: {vix['level']}")
        lines.append(f"    영향: {vix['impact']}")

    # 인플레이션
    inflation = macro_result.get("inflation", {})
    if inflation.get("available"):
        lines.append("")
        lines.append("  [인플레이션 환경]")
        lines.append(f"    추세: {inflation['trend']}")
        lines.append(f"    영향: {inflation['impact']}")

    # 금/은 비율
    gsr = macro_result.get("gold_silver_ratio", {})
    if gsr.get("available"):
        lines.append("")
        lines.append("  [금/은 비율 (Gold/Silver Ratio)]")
        lines.append(f"    현재 비율: {gsr['ratio']}")
        lines.append(f"    해석: {gsr['interpretation']}")
        lines.append(f"    은 신호: {gsr['silver_signal']}")

    # 원유/금 비율
    ogr = macro_result.get("oil_gold_ratio", {})
    if ogr.get("available"):
        lines.append("")
        lines.append("  [원유/금 비율]")
        lines.append(f"    {ogr['barrels_per_oz']}")
        lines.append(f"    해석: {ogr['interpretation']}")

    # 상대 강도
    rs = macro_result.get("relative_strength", {})
    if rs.get("rankings"):
        lines.append("")
        lines.append("  [원자재 상대 강도 (월간 수익률)]")
        for name, ret in rs["rankings"].items():
            bar = _draw_bar(ret, 30)
            lines.append(f"    {name:<18s}: {ret:>+7.2f}% {bar}")

    # 종합 매크로 점수
    ms = macro_result.get("macro_score", {})
    lines.append("")
    lines.append(sub_divider)
    lines.append(f"  매크로 종합 점수: {ms.get('score', 0):+.1f}")
    lines.append(f"  해석: {ms.get('interpretation', 'N/A')}")
    lines.append(divider)

    return "\n".join(lines)


def generate_investment_guide(all_results: dict[str, dict], macro_result: dict) -> str:
    """종합 투자 가이드"""
    lines = []
    divider = "=" * 78
    sub_divider = "-" * 78

    lines.append("")
    lines.append(divider)
    lines.append("  원자재 종합 투자 가이드")
    lines.append(f"  생성 일시: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(divider)

    # 한눈에 보기
    lines.append("")
    lines.append("[ 원자재별 매매 신호 요약 ]")
    lines.append(sub_divider)
    lines.append(f"  {'원자재':<18s} {'현재가':>12s} {'종합점수':>8s} {'판정':<24s} {'추천행동'}")
    lines.append(f"  {'-'*18} {'-'*12} {'-'*8} {'-'*24} {'-'*30}")

    ranked = sorted(all_results.items(), key=lambda x: x[1].get("composite_score", 0), reverse=True)

    for name, result in ranked:
        price = result.get("price", 0)
        score = result.get("composite_score", 0)
        signal = result.get("final_signal", "N/A")
        action = result.get("action", "N/A")
        lines.append(f"  {name:<18s} ${price:>10,.2f} {score:>+7.1f}  {signal:<24s} {action}")

    # 매크로 환경 요약
    ms = macro_result.get("macro_score", {})
    lines.append("")
    lines.append(f"  매크로 환경 점수: {ms.get('score', 0):+.1f} ({ms.get('interpretation', 'N/A')})")

    # 포트폴리오 배분 제안
    lines.append("")
    lines.append("[ 포트폴리오 배분 제안 ]")
    lines.append(sub_divider)
    _append_portfolio_suggestion(lines, ranked, macro_result)

    # 투자 전략
    lines.append("")
    lines.append("[ 투자 전략 가이드 ]")
    lines.append(sub_divider)
    _append_strategy_guide(lines, ranked, macro_result)

    # 주의사항
    lines.append("")
    lines.append("[ 주의사항 ]")
    lines.append(sub_divider)
    lines.append("  1. 본 분석은 기술적 지표와 매크로 데이터 기반 참고 자료입니다.")
    lines.append("  2. 투자 결정은 본인의 판단과 책임 하에 이루어져야 합니다.")
    lines.append("  3. 원자재 선물은 레버리지가 높아 원금 손실 위험이 있습니다.")
    lines.append("  4. 분산투자와 적절한 손절매 설정을 권장합니다.")
    lines.append("  5. 지정학적 리스크, 공급망 이슈 등 비정량적 요인도 고려하세요.")
    lines.append("")
    lines.append(divider)

    return "\n".join(lines)


# === 헬퍼 함수 ===

def _signal_to_korean(signal: str) -> str:
    return {"BUY": "매수", "SELL": "매도", "NEUTRAL": "중립"}.get(signal, signal)


def _draw_score_gauge(score: float) -> str:
    """점수 게이지 시각화"""
    normalized = (score + 100) / 200  # 0 ~ 1
    bar_len = 40
    pos = int(normalized * bar_len)
    pos = max(0, min(bar_len - 1, pos))

    bar = list("." * bar_len)
    bar[bar_len // 2] = "|"  # 중앙선
    bar[pos] = "#"

    return f"  강력매도 [{' '.join(bar[:10])}|{''.join(bar[10:20])}|{''.join(bar[20:30])}|{' '.join(bar[30:])}] 강력매수"


def _draw_bar(value: float, max_width: int = 20) -> str:
    """수평 바 차트"""
    max_val = max(abs(value), 1)
    width = int(abs(value) / max_val * max_width / 2)
    width = max(1, min(max_width, width))
    if value >= 0:
        return "+" * width
    else:
        return "-" * width


def _append_indicator_values(lines: list, ind: dict):
    """기술 지표값 출력"""
    pairs = [
        ("RSI (14)", ind.get("rsi_14"), "{:.1f}"),
        ("RSI (21)", ind.get("rsi_21"), "{:.1f}"),
        ("MACD", ind.get("macd"), "{:.4f}"),
        ("MACD Signal", ind.get("macd_signal"), "{:.4f}"),
        ("MACD Hist", ind.get("macd_hist"), "{:.4f}"),
        ("Stochastic %K", ind.get("stoch_k"), "{:.1f}"),
        ("Stochastic %D", ind.get("stoch_d"), "{:.1f}"),
        ("ADX (14)", ind.get("adx"), "{:.1f}"),
        ("+DI", ind.get("plus_di"), "{:.1f}"),
        ("-DI", ind.get("minus_di"), "{:.1f}"),
        ("Williams %R", ind.get("williams_r"), "{:.1f}"),
        ("CCI (20)", ind.get("cci"), "{:.0f}"),
        ("MFI (14)", ind.get("mfi"), "{:.1f}"),
        ("ATR (14)", ind.get("atr"), "{:.4f}"),
        ("ATR%", ind.get("atr_pct"), "{:.2f}%"),
        ("BB %B", ind.get("bb_pct"), "{:.3f}"),
        ("BB Width", ind.get("bb_width"), "{:.4f}"),
        ("ROC (10)", ind.get("roc_10"), "{:+.2f}%"),
        ("ROC (21)", ind.get("roc_21"), "{:+.2f}%"),
        ("SMA 20", ind.get("sma_20"), "${:,.2f}"),
        ("SMA 50", ind.get("sma_50"), "${:,.2f}"),
        ("SMA 200", ind.get("sma_200"), "${:,.2f}"),
        ("EMA 20", ind.get("ema_20"), "${:,.2f}"),
        ("EMA 50", ind.get("ema_50"), "${:,.2f}"),
    ]

    col1 = pairs[:12]
    col2 = pairs[12:]

    for i in range(max(len(col1), len(col2))):
        left = ""
        right = ""
        if i < len(col1):
            name, val, fmt = col1[i]
            if val is not None:
                left = f"  {name:<16s}: {fmt.format(val):>12s}"
            else:
                left = f"  {name:<16s}: {'N/A':>12s}"
        if i < len(col2):
            name, val, fmt = col2[i]
            if val is not None:
                right = f"  {name:<16s}: {fmt.format(val):>12s}"
            else:
                right = f"  {name:<16s}: {'N/A':>12s}"
        lines.append(f"{left:<42s}{right}")


def _append_risk_management(lines: list, ind: dict, signal_result: dict):
    """리스크 관리 제안"""
    close = ind.get("close", 0)
    atr = ind.get("atr")

    if atr and close:
        # ATR 기반 손절/익절
        stop_loss_1 = close - (atr * 2)
        stop_loss_2 = close - (atr * 3)
        take_profit_1 = close + (atr * 2)
        take_profit_2 = close + (atr * 3)

        lines.append(f"  ATR 기반 손절/익절 레벨 (현재가: ${close:,.2f}, ATR: ${atr:,.2f})")
        lines.append(f"    손절 1단계 (2x ATR): ${stop_loss_1:,.2f} ({((stop_loss_1-close)/close)*100:+.2f}%)")
        lines.append(f"    손절 2단계 (3x ATR): ${stop_loss_2:,.2f} ({((stop_loss_2-close)/close)*100:+.2f}%)")
        lines.append(f"    익절 1단계 (2x ATR): ${take_profit_1:,.2f} ({((take_profit_1-close)/close)*100:+.2f}%)")
        lines.append(f"    익절 2단계 (3x ATR): ${take_profit_2:,.2f} ({((take_profit_2-close)/close)*100:+.2f}%)")

    # 지지선 기반 손절
    sr = signal_result.get("support_resistance", {})
    supports = sr.get("supports", {})
    if supports:
        nearest_support = list(supports.values())[0]
        lines.append(f"    최근접 지지선 기반 손절: ${nearest_support:,.2f} ({((nearest_support-close)/close)*100:+.2f}%)")

    lines.append("")
    lines.append("  포지션 크기 권장:")
    vol = signal_result.get("volatility", {})
    vol_level = vol.get("level", "보통")
    if vol_level in ("매우 높음", "높음"):
        lines.append("    변동성이 높으므로 소량 진입 (총 자본의 2-3% 이내) 권장")
    elif vol_level == "보통":
        lines.append("    일반적 포지션 크기 (총 자본의 3-5%) 가능")
    else:
        lines.append("    변동성이 낮아 상대적으로 큰 포지션 (총 자본의 5-7%) 가능")


def _append_portfolio_suggestion(lines: list, ranked: list, macro_result: dict):
    """포트폴리오 배분 제안"""
    strong_buys = [(n, r) for n, r in ranked if r.get("composite_score", 0) >= 30]
    buys = [(n, r) for n, r in ranked if 10 <= r.get("composite_score", 0) < 30]
    neutrals = [(n, r) for n, r in ranked if -10 <= r.get("composite_score", 0) < 10]
    sells = [(n, r) for n, r in ranked if r.get("composite_score", 0) < -10]

    if strong_buys:
        lines.append("  강력 매수 대상 (비중 확대 추천):")
        for name, r in strong_buys:
            lines.append(f"    - {name} (점수: {r['composite_score']:+.1f})")

    if buys:
        lines.append("  매수 대상 (분할 매수 고려):")
        for name, r in buys:
            lines.append(f"    - {name} (점수: {r['composite_score']:+.1f})")

    if neutrals:
        lines.append("  관망 대상:")
        for name, r in neutrals:
            lines.append(f"    - {name} (점수: {r['composite_score']:+.1f})")

    if sells:
        lines.append("  매도/회피 대상:")
        for name, r in sells:
            lines.append(f"    - {name} (점수: {r['composite_score']:+.1f})")

    # 배분 비율 제안
    total_positives = len(strong_buys) + len(buys)
    if total_positives > 0:
        lines.append("")
        lines.append("  추천 배분 비율:")
        remaining = 100
        for name, r in strong_buys:
            alloc = min(40, remaining // max(1, total_positives))
            remaining -= alloc
            lines.append(f"    {name}: {alloc}%")
        for name, r in buys:
            alloc = min(25, remaining // max(1, len(buys)))
            remaining -= alloc
            lines.append(f"    {name}: {alloc}%")
        if remaining > 0:
            lines.append(f"    현금 보유: {remaining}%")
    else:
        lines.append("")
        lines.append("  현재 매수 적합 원자재 없음 - 현금 비중 확대 또는 관망 권장")


def _append_strategy_guide(lines: list, ranked: list, macro_result: dict):
    """투자 전략 가이드"""
    ms = macro_result.get("macro_score", {})
    macro_score = ms.get("score", 0)

    lines.append("  [단기 전략 (1-4주)]")
    short_term_buys = [n for n, r in ranked if r.get("composite_score", 0) >= 20]
    if short_term_buys:
        lines.append(f"    매수 유망: {', '.join(short_term_buys)}")
        lines.append("    전략: 기술적 반등 또는 추세 추종 매매")
    else:
        lines.append("    단기적으로 매수 유망 원자재 제한적 - 관망 또는 단기 트레이딩만")

    lines.append("")
    lines.append("  [중기 전략 (1-3개월)]")
    if macro_score > 10:
        lines.append("    매크로 환경이 원자재에 유리 - 비중 확대 기회")
    elif macro_score < -10:
        lines.append("    매크로 환경이 원자재에 불리 - 보수적 접근 필요")
    else:
        lines.append("    매크로 환경 중립 - 선별적 접근")

    # 금/은 비율 기반 전략
    gsr = macro_result.get("gold_silver_ratio", {})
    if gsr.get("available"):
        ratio = gsr.get("ratio", 0)
        if ratio > 80:
            lines.append(f"    금/은 비율 {ratio:.0f}: 은이 상대적 저평가, 은 비중 확대 고려")
        elif ratio < 60:
            lines.append(f"    금/은 비율 {ratio:.0f}: 금이 상대적 저평가, 금 비중 확대 고려")

    lines.append("")
    lines.append("  [장기 전략 (6개월+)]")
    lines.append("    - 인플레이션 헤지: 금, 은 (실물 자산 가치 보존)")
    lines.append("    - 경기 회복 베팅: 구리, 원유 (산업 수요 회복)")
    lines.append("    - 분산투자: 원자재 포트폴리오 내 상관관계 낮은 자산 조합")
    lines.append("    - 정기적 리밸런싱: 월 1회 포지션 재평가 권장")
