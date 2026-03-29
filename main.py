#!/usr/bin/env python3
"""
원자재 투자 신호 분석 시스템
Gold, Silver, Copper, Crude Oil 등 주요 원자재에 대한
기술적 분석 + 매크로 분석 기반 종합 매매 신호 생성

사용법:
    python main.py              # 전체 원자재 분석 (실시간 데이터)
    python main.py --demo       # 데모 모드 (샘플 데이터)
    python main.py --commodity Gold   # 특정 원자재만 분석
    python main.py --quick      # 빠른 요약만 출력
"""

import argparse
import sys
from datetime import datetime

from src.technical_analysis import compute_all_indicators, get_indicator_summary
from src.signal_generator import generate_signals
from src.macro_analysis import analyze_macro_environment
from src.report_generator import generate_full_report, generate_macro_report, generate_investment_guide


def main():
    parser = argparse.ArgumentParser(description="원자재 투자 신호 분석 시스템")
    parser.add_argument("--commodity", "-c", type=str, help="특정 원자재만 분석 (예: Gold, Silver, Copper, 'Crude Oil (WTI)')")
    parser.add_argument("--quick", "-q", action="store_true", help="빠른 요약만 출력")
    parser.add_argument("--period", "-p", type=str, default="2y", help="데이터 기간 (기본: 2y)")
    parser.add_argument("--demo", "-d", action="store_true", help="데모 모드 (샘플 데이터 사용)")
    args = parser.parse_args()

    print("=" * 78)
    print("  원자재 투자 신호 분석 시스템 (Commodity Trading Signal Analyzer)")
    print(f"  실행 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)

    # 1. 데이터 수집
    use_demo = args.demo

    if not use_demo:
        try:
            from src.data_fetcher import fetch_all_commodities, fetch_macro_data, get_latest_prices
            print("\n[1/4] 원자재 가격 데이터 수집 중 (실시간)...")
            commodity_data = fetch_all_commodities(period=args.period)
            if not commodity_data:
                print("  실시간 데이터 수집 실패. 데모 모드로 전환합니다.")
                use_demo = True
        except Exception as e:
            print(f"  데이터 수집 오류: {e}")
            print("  데모 모드로 전환합니다.")
            use_demo = True

    if use_demo:
        from src.sample_data import generate_all_sample_commodities, generate_all_sample_macro
        from src.data_fetcher import get_latest_prices
        print("\n[1/4] 원자재 가격 데이터 생성 중 (데모 모드)...")
        print("  * 데모 모드: 시뮬레이션 데이터 기반 분석입니다.")
        print("  * 실제 투자 시 실시간 데이터를 사용하세요. (--demo 옵션 제거)")
        commodity_data = generate_all_sample_commodities()

    print(f"  수집 완료: {', '.join(commodity_data.keys())}")

    # 특정 원자재 필터
    if args.commodity:
        filtered = {k: v for k, v in commodity_data.items() if args.commodity.lower() in k.lower()}
        if not filtered:
            print(f"  [오류] '{args.commodity}'에 해당하는 원자재를 찾을 수 없습니다.")
            print(f"  사용 가능: {', '.join(commodity_data.keys())}")
            sys.exit(1)
        commodity_data = filtered

    if not use_demo:
        print("\n[2/4] 매크로 지표 데이터 수집 중...")
        macro_data = fetch_macro_data(period=args.period)
    else:
        print("\n[2/4] 매크로 지표 데이터 생성 중 (데모 모드)...")
        macro_data = generate_all_sample_macro()
    print(f"  수집 완료: {', '.join(macro_data.keys())}")

    # 2. 기술적 분석
    print("\n[3/4] 기술적 분석 실행 중...")
    all_results = {}

    for name, df in commodity_data.items():
        print(f"  분석 중: {name}...")

        # 기술 지표 계산
        df_with_indicators = compute_all_indicators(df)
        indicators = get_indicator_summary(df_with_indicators)

        # 매매 신호 생성
        signal_result = generate_signals(indicators, df_with_indicators)

        # 가격 정보
        price_info = get_latest_prices({name: df}).get(name, {})

        all_results[name] = {
            "df": df_with_indicators,
            "indicators": indicators,
            "signal_result": signal_result,
            "price_info": price_info,
            "composite_score": signal_result["composite_score"],
            "final_signal": signal_result["final_signal"],
            "action": signal_result["action"],
            "price": price_info.get("price", 0),
        }

    # 3. 매크로 분석
    print("\n[4/4] 매크로 환경 분석 중...")
    macro_result = analyze_macro_environment(commodity_data, macro_data)

    # 4. 리포트 출력
    if args.quick:
        _print_quick_summary(all_results, macro_result)
    else:
        _print_full_report(all_results, macro_result)


def _print_quick_summary(all_results: dict, macro_result: dict):
    """빠른 요약 출력"""
    print("\n" + "=" * 78)
    print("  원자재 매매 신호 빠른 요약")
    print("=" * 78)
    print(f"\n  {'원자재':<18s} {'현재가':>12s} {'점수':>7s}  {'판정':<24s}")
    print(f"  {'-'*18} {'-'*12} {'-'*7}  {'-'*24}")

    ranked = sorted(all_results.items(), key=lambda x: x[1]["composite_score"], reverse=True)
    for name, r in ranked:
        print(f"  {name:<18s} ${r['price']:>10,.2f} {r['composite_score']:>+6.1f}  {r['final_signal']}")

    ms = macro_result.get("macro_score", {})
    print(f"\n  매크로 점수: {ms.get('score', 0):+.1f} - {ms.get('interpretation', 'N/A')}")
    print("=" * 78)


def _print_full_report(all_results: dict, macro_result: dict):
    """전체 리포트 출력"""
    # 매크로 환경 리포트
    print(generate_macro_report(macro_result))

    # 원자재별 상세 리포트
    for name, r in all_results.items():
        print(generate_full_report(
            commodity_name=name,
            price_info=r["price_info"],
            indicators=r["indicators"],
            signal_result=r["signal_result"],
            macro_result=macro_result,
        ))

    # 종합 투자 가이드
    guide_data = {name: r for name, r in all_results.items()}
    print(generate_investment_guide(guide_data, macro_result))


if __name__ == "__main__":
    main()
