#!/usr/bin/env python3
"""
원자재 규칙기반 자동투자 시스템

사람의 판단이 개입할 지점을 구조적으로 제거한 투자 실행기.
시세 확인, 뉴스 해석, 재량 매매가 워크플로에 존재하지 않는다.

명령:
    python auto_invest.py backtest      # 규칙 검증 (전체 구간)
    python auto_invest.py walkforward   # 규칙 검증 (검증 구간 전용) ← 이것이 진짜 성적표
    python auto_invest.py status        # 현재 상태 / 다음 리밸런싱일
    python auto_invest.py rebalance     # 리밸런싱 실행 (예정일에만 동작)
    python auto_invest.py rules         # 현재 규칙과 변경 이력 확인

일상 사용법: 월 1회 리밸런싱일에 `rebalance` 한 번. 그 외에는 실행하지 않는다.
"""

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.automation import (
    Journal,
    RuleViolation,
    build_backtest_config,
    check_schedule,
    commit_plan,
    load_rules,
    next_n_dates,
    plan_rebalance,
)
from src.backtest import (
    build_price_panel,
    compare_strategies,
    format_metrics_table,
    format_walk_forward,
    run_backtest,
    walk_forward,
)
from src.strategies import (
    BlendedMomentum,
    BuyAndHold,
    DualMomentum,
    MovingAverageCross,
    TimeSeriesMomentum,
    TrendEnsemble,
    build_strategy,
)

DIVIDER = "=" * 78
SUB = "-" * 78


# --------------------------------------------------------------------------
# 데이터 로딩
# --------------------------------------------------------------------------

def load_panel(args) -> pd.DataFrame:
    """가격 패널 로드. 실데이터 우선, 실패 시 합성 데이터."""
    days = int(args.years * 252)

    if not args.demo:
        try:
            from src.data_fetcher import fetch_all_commodities

            print(f"  실시간 데이터 수집 중 ({args.years}년)...")
            data = fetch_all_commodities(period=f"{int(args.years)}y")
            if data:
                panel = build_price_panel(data)
                if len(panel) >= 252:
                    print(f"  실데이터 {len(panel)}거래일 / {len(panel.columns)}종목")
                    return panel
            print("  실시간 데이터 수집 실패 → 합성 데이터로 전환")
        except Exception as e:
            print(f"  데이터 수집 오류: {e} → 합성 데이터로 전환")

    from src.sample_data import generate_backtest_universe

    print(f"  합성 데이터 생성 중 ({args.years}년, seed={args.seed})...")
    print("  ※ 합성 데이터입니다. 코드 동작 검증용이며 전략의 실제 유효성을")
    print("    증명하지 않습니다. 실투자 전 반드시 실데이터로 재검증하세요.")
    data = generate_backtest_universe(seed=args.seed, days=days)
    return build_price_panel(data)


def filter_universe(panel: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """규칙에 정의된 유니버스로 제한."""
    universe = rules.get("portfolio", {}).get("universe")
    if not universe:
        return panel
    cols = [a for a in universe if a in panel.columns]
    if not cols:
        raise SystemExit(
            f"유니버스 {universe} 중 사용 가능한 데이터가 없습니다.\n"
            f"보유 데이터: {list(panel.columns)}"
        )
    return panel[cols]


# --------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------

def cmd_backtest(args) -> int:
    rules = load_rules(args.config)
    panel = filter_universe(load_panel(args), rules)
    cfg = build_backtest_config(rules)

    print()
    print(DIVIDER)
    print("  규칙 검증 — 전체 구간 백테스트")
    print(DIVIDER)
    print(f"  기간      : {panel.index[0].date()} ~ {panel.index[-1].date()} ({len(panel)}거래일)")
    print(f"  유니버스  : {', '.join(panel.columns)}")
    print(f"  리밸런싱  : {cfg.rebalance}")
    print(f"  거래비용  : 편도 {cfg.cost_bps:.0f}bp + 슬리피지 {cfg.slippage_bps:.0f}bp")
    print(f"  변동성목표: {cfg.sizing.target_vol:.0%}  자산상한 {cfg.sizing.max_weight:.0%}")
    print()

    strategies = [
        build_strategy(rules["strategy"]),
        TrendEnsemble(),
        TimeSeriesMomentum(),
        BlendedMomentum(),
        DualMomentum(),
        MovingAverageCross(50, 200),
        BuyAndHold(),
    ]

    results = compare_strategies(panel, strategies, cfg)
    metrics = {name: r.metrics for name, r in results.items()}

    print("  [전략별 성과 비교]")
    print(format_metrics_table(metrics))
    print()

    primary = build_strategy(rules["strategy"])
    main = results[primary.name]
    m = main.metrics

    print(SUB)
    print(f"  [채택 전략 상세] {primary.describe()}")
    print(SUB)
    print(f"    누적수익률     : {m.total_return:>9.2%}")
    print(f"    CAGR           : {m.cagr:>9.2%}")
    print(f"    변동성         : {m.volatility:>9.2%}")
    print(f"    Sharpe         : {m.sharpe:>9.2f}")
    print(f"    Sortino        : {m.sortino:>9.2f}")
    print(f"    최대낙폭(MDD)  : {m.max_drawdown:>9.2%}")
    print(f"    Calmar         : {m.calmar:>9.2f}")
    print(f"    Ulcer Index    : {m.ulcer_index:>9.4f}")
    print(f"    최고의 해      : {m.best_year:>9.2%}")
    print(f"    최악의 해      : {m.worst_year:>9.2%}")
    print(f"    플러스 월 비율 : {m.positive_months_pct:>8.1f}%")
    print(f"    평균 익스포저  : {m.avg_exposure:>9.2%}  (나머지는 현금)")
    print(f"    연 회전율      : {m.annual_turnover:>9.1%}")
    print(f"    연 비용부담    : {m.total_cost_drag:>9.2%}  ← 수익률에서 이미 차감됨")
    print(f"    리밸런싱 횟수  : {len(main.rebalance_dates):>9d}회")
    print()

    print("  [현재 목표 비중 — 마지막 리밸런싱 기준]")
    last_w = main.weights.iloc[-1]
    for asset, w in last_w.sort_values(ascending=False).items():
        if abs(w) > 1e-4:
            print(f"    {asset:<20s} {w:>7.2%}")
    cash = 1.0 - last_w.abs().sum()
    print(f"    {'현금':<20s} {cash:>7.2%}")

    print()
    print(DIVIDER)
    print("  주의: 전체 구간 백테스트는 과최적화에 취약합니다.")
    print("        실제 기대 성과는 `walkforward` 명령으로 확인하세요.")
    print(DIVIDER)
    return 0


# --------------------------------------------------------------------------
# walkforward
# --------------------------------------------------------------------------

def cmd_walkforward(args) -> int:
    rules = load_rules(args.config)
    panel = filter_universe(load_panel(args), rules)
    cfg = build_backtest_config(rules)
    val = rules.get("validation", {})

    folds = args.folds or val.get("walkforward_folds", 5)
    min_train = val.get("min_train_years", 3.0)

    print()
    print(DIVIDER)
    print("  규칙 검증 — 워크포워드 (Out-of-Sample)")
    print(DIVIDER)
    print(f"  기간      : {panel.index[0].date()} ~ {panel.index[-1].date()} ({len(panel)}거래일)")
    print(f"  폴드 수   : {folds}   최초 학습기간: {min_train}년")
    print()
    print("  각 폴드에서 학습 구간만 보고 전략을 고르고, 그 선택을 다음 구간에")
    print("  그대로 적용합니다. 아래 검증 구간 성과가 실제로 기대 가능한 값입니다.")
    print()

    candidates = [
        build_strategy(rules["strategy"]),
        TrendEnsemble(),
        TimeSeriesMomentum(),
        BlendedMomentum(),
        DualMomentum(),
    ]

    try:
        result = walk_forward(panel, candidates, cfg, n_folds=folds, min_train_years=min_train)
    except ValueError as e:
        print(f"  [오류] {e}")
        return 1

    print(format_walk_forward(result))
    print()

    gov = rules.get("governance", {})
    min_sharpe = gov.get("min_oos_sharpe", 0.4)
    passed = result.oos_metrics.sharpe >= min_sharpe

    print(DIVIDER)
    print(f"  규칙서 기준 (min_oos_sharpe = {min_sharpe}):")
    if passed:
        print(f"  통과 — 검증 Sharpe {result.oos_metrics.sharpe:.2f} >= {min_sharpe}")
        print("  이 규칙으로 운용을 시작할 수 있습니다.")
    else:
        print(f"  미달 — 검증 Sharpe {result.oos_metrics.sharpe:.2f} < {min_sharpe}")
        print("  이 규칙은 채택하지 마세요. 파라미터를 바꿔가며 통과할 때까지")
        print("  재시도하는 것은 과최적화입니다. 전략 아이디어 자체를 재검토하세요.")
    print(DIVIDER)
    return 0 if passed else 2


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------

def cmd_status(args) -> int:
    rules = load_rules(args.config)
    journal = Journal(args.journal)
    freq = rules.get("schedule", {}).get("frequency", "monthly")
    sched = check_schedule(freq, tolerance_days=rules.get("schedule", {}).get("tolerance_days", 3))

    print()
    print(DIVIDER)
    print("  포트폴리오 상태")
    print(DIVIDER)
    print(f"  오늘          : {sched.today}")
    print(f"  리밸런싱 주기 : {freq}")

    if sched.is_rebalance_day:
        print(f"  상태          : 오늘이 리밸런싱일입니다")
        print()
        print("    실행: python auto_invest.py rebalance")
    else:
        print(f"  상태          : 리밸런싱일 아님")
        print(f"  다음 예정일   : {sched.next_date} ({sched.days_until_next}일 남음)")
        print()
        print("    오늘 할 일은 없습니다. 시세를 확인할 이유도 없습니다.")

    current = journal.current_weights()
    print()
    print("  [현재 보유 비중]")
    if current:
        invested = sum(abs(w) for w in current.values())
        for asset, w in sorted(current.items(), key=lambda x: -abs(x[1])):
            if abs(w) > 1e-4:
                print(f"    {asset:<20s} {w:>7.2%}")
        print(f"    {'현금':<20s} {1.0 - invested:>7.2%}")
    else:
        print("    (아직 실행된 리밸런싱이 없습니다)")

    last = journal.last_decision()
    if last:
        print()
        print("  [마지막 의사결정]")
        print(f"    일자      : {last['decision_date']}")
        print(f"    전략      : {last['strategy']}")
        print(f"    규칙 해시 : {last['rule_hash']}")
        print(f"    실행 여부 : {'실행됨' if last.get('executed') else '미실행(계획만)'}")
        print(f"    주문 수   : {len(last.get('orders', []))}건")

    print()
    print("  [향후 리밸런싱 예정일]")
    for d in next_n_dates(freq, n=6):
        print(f"    {d}  ({d.strftime('%a')})")
    print()
    print("  위 날짜를 달력에 등록하고, 그 사이에는 이 시스템을 실행하지 마세요.")
    print(DIVIDER)
    return 0


# --------------------------------------------------------------------------
# rebalance
# --------------------------------------------------------------------------

def cmd_rebalance(args) -> int:
    rules = load_rules(args.config)
    journal = Journal(args.journal)

    print()
    print(DIVIDER)
    print("  리밸런싱 실행")
    print(DIVIDER)

    panel = filter_universe(load_panel(args), rules)

    try:
        plan = plan_rebalance(
            panel=panel,
            rules=rules,
            journal=journal,
            force=args.force,
            confirm_change=args.confirm_rule_change,
            change_reason=args.reason,
        )
    except RuleViolation as e:
        print()
        print("  [실행 중단] 규칙 위반")
        print(SUB)
        for line in str(e).split("\n"):
            print(f"  {line}")
        print(DIVIDER)
        return 3

    for w in plan.warnings:
        print(f"  [알림] {w}")
    if plan.warnings:
        print()

    print(f"  판정      : {plan.reason}")
    print(f"  규칙 해시 : {plan.rule_hash}")

    if not plan.should_act:
        print(f"  다음 예정 : {plan.next_rebalance} ({plan.days_until_next}일 남음)")
        print()
        print("  아무 작업도 하지 않습니다. 이것이 정상 동작입니다.")
        print(DIVIDER)
        return 0

    print(f"  전략      : {plan.strategy_name}")
    print()

    print("  [목표 비중]")
    print(f"    {'자산':<20s} {'현재':>8s} {'목표':>8s} {'변화':>8s}")
    print("    " + "-" * 48)
    all_assets = sorted(set(plan.target_weights) | set(plan.current_weights))
    for asset in all_assets:
        cur = plan.current_weights.get(asset, 0.0)
        tgt = plan.target_weights.get(asset, 0.0)
        if abs(cur) < 1e-4 and abs(tgt) < 1e-4:
            continue
        print(f"    {asset:<20s} {cur:>7.2%} {tgt:>8.2%} {tgt - cur:>+8.2%}")
    print(f"    {'현금':<20s} {'':>8s} {plan.cash_weight:>8.2%}")
    print()

    if plan.orders:
        print("  [주문서]")
        print(f"    {'자산':<20s} {'구분':<6s} {'금액(USD)':>12s} {'비중변화':>10s}")
        print("    " + "-" * 52)
        for o in plan.orders:
            print(
                f"    {o.asset:<20s} {o.side:<6s} {o.notional:>12,.0f} {o.weight_delta:>+9.2%}"
            )
        print()
        print(f"    총 회전율 : {plan.turnover:.2%}")
        cfg = build_backtest_config(rules)
        print(f"    예상 비용 : {plan.turnover * cfg.round_trip_cost() * rules['portfolio']['capital']:,.0f} USD")
    else:
        print("  [주문서] 매매할 것이 없습니다 (전 종목 무거래 밴드 내).")

    print()

    if args.dry_run:
        commit_plan(plan, journal, executed=False, note="dry-run")
        print("  DRY-RUN 모드 — 계획만 저널에 기록했습니다. 보유 비중은 변경되지 않습니다.")
        print("  실제 반영하려면 --execute 를 붙여 다시 실행하세요.")
    elif args.execute:
        commit_plan(plan, journal, executed=True, note=args.note)
        print("  저널에 실행 기록을 남겼습니다.")
        print("  이제 위 주문서대로 브로커에서 체결하세요.")
        print(f"  다음 리밸런싱: {plan.next_rebalance} — 그때까지 계좌를 열지 마세요.")
    else:
        print("  [미실행] 계획만 표시했습니다. 저널에 기록되지 않았습니다.")
        print("    --dry-run  : 계획을 저널에 기록 (보유 비중 미변경)")
        print("    --execute  : 실행으로 확정 (이후 '현재 비중'의 기준이 됨)")

    print(DIVIDER)
    return 0


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------

def cmd_rules(args) -> int:
    from src.automation.journal import config_hash

    rules = load_rules(args.config)
    journal = Journal(args.journal)

    print()
    print(DIVIDER)
    print("  현재 규칙")
    print(DIVIDER)
    print(f"  파일      : {args.config}")
    print(f"  해시      : {config_hash(rules)}")
    print()

    p = rules.get("portfolio", {})
    r = rules.get("risk", {})
    s = rules.get("schedule", {})
    e = rules.get("execution", {})
    g = rules.get("governance", {})

    print(f"  자본          : {p.get('capital', 0):,.0f} USD")
    print(f"  유니버스      : {', '.join(p.get('universe', []))}")
    print(f"  전략          : {rules.get('strategy', {}).get('name', 'n/a')}")
    print(f"  리밸런싱      : {s.get('frequency')} (허용오차 {s.get('tolerance_days')}일)")
    print(f"  변동성 목표   : {r.get('target_volatility', 0):.0%}")
    print(f"  자산 상한     : {r.get('max_weight_per_asset', 0):.0%}")
    print(f"  총 익스포저   : {r.get('max_gross_exposure', 0):.0%}")
    print(f"  숏 허용       : {'예' if r.get('allow_short') else '아니오'}")
    print(f"  서킷브레이커  : {r.get('max_drawdown_stop') or '사용 안 함'}")
    print(f"  무거래 밴드   : {e.get('no_trade_band', 0):.1%}")
    print(f"  쿨링오프      : {g.get('cooling_off_days', 0)}일")

    changes = journal.read_rule_changes()
    print()
    print("  [규칙 변경 이력]")
    if not changes:
        print("    (없음 — 아직 실행된 적이 없습니다)")
    else:
        for c in changes:
            ts = c["timestamp"][:19].replace("T", " ")
            print(f"    {ts}  {c['old_hash'] or '(최초)'} → {c['new_hash']}")
            print(f"      사유: {c['reason']}")
            print(f"      발효: {c['effective_date']}")

        recent = journal.rule_change_count(365)
        limit = g.get("max_rule_changes_per_year", 2)
        print()
        print(f"    최근 1년 변경 횟수: {recent}회 (규칙서 상한 {limit}회)")
        if recent > limit:
            print("    경고: 상한을 초과했습니다. 규칙을 자주 바꾸면 규칙이 아닙니다.")

    print(DIVIDER)
    return 0


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="원자재 규칙기반 자동투자 시스템",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--config", default="config/rules.yaml", help="규칙 파일 경로")
        p.add_argument("--journal", default="journal", help="저널 디렉터리")
        p.add_argument("--demo", action="store_true", help="합성 데이터 사용")
        p.add_argument("--years", type=float, default=10.0, help="데이터 기간(년)")
        p.add_argument("--seed", type=int, default=7, help="합성 데이터 시드")

    p_bt = sub.add_parser("backtest", help="전체 구간 백테스트")
    common(p_bt)
    p_bt.set_defaults(func=cmd_backtest)

    p_wf = sub.add_parser("walkforward", help="워크포워드 검증 (실제 성적표)")
    common(p_wf)
    p_wf.add_argument("--folds", type=int, default=None, help="검증 구간 수")
    p_wf.set_defaults(func=cmd_walkforward)

    p_st = sub.add_parser("status", help="현재 상태 및 다음 리밸런싱일")
    common(p_st)
    p_st.set_defaults(func=cmd_status)

    p_rb = sub.add_parser("rebalance", help="리밸런싱 실행")
    common(p_rb)
    p_rb.add_argument("--execute", action="store_true", help="실행으로 확정")
    p_rb.add_argument("--dry-run", action="store_true", help="계획만 저널에 기록")
    p_rb.add_argument("--force", action="store_true", help="예정일이 아니어도 계산 (점검용)")
    p_rb.add_argument("--confirm-rule-change", action="store_true", help="규칙 변경 승인")
    p_rb.add_argument("--reason", default="", help="규칙 변경 사유")
    p_rb.add_argument("--note", default="", help="저널 메모")
    p_rb.set_defaults(func=cmd_rebalance)

    p_ru = sub.add_parser("rules", help="규칙 및 변경 이력 확인")
    common(p_ru)
    p_ru.set_defaults(func=cmd_rules)

    args = parser.parse_args()
    try:
        return args.func(args)
    except FileNotFoundError as e:
        print(f"\n[오류] {e}")
        return 1
    except KeyboardInterrupt:
        print("\n중단되었습니다.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
