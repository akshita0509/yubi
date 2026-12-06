"""CLI: python -m bondengine.cli data/sample_termsheets.json [--schedule]"""
import json
import sys
from datetime import date

from .models import Bond
from .pricing import price
from .risk import risk
from .yield_solver import solve_yield


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    show_schedule = "--schedule" in argv
    args = [a for a in argv if a != "--schedule"]
    if len(args) != 1:
        print("usage: python -m bondengine.cli <termsheets.json> [--schedule]", file=sys.stderr)
        return 2
    with open(args[0], encoding="utf-8") as f:
        sheets = json.load(f)

    print(f"{'id':<5}{'settle':<12}{'yield':>8}{'clean':>12}{'accrued':>10}{'dirty':>12}{'ytm(from clean)':>17}{'Dmac':>8}{'Dmod':>8}{'convex':>9}{'DV01':>9}  flows")
    for s in sheets:
        bond = Bond.from_dict(s)
        flows = bond.cash_flows()
        settle = date.fromisoformat(s["settlement"])
        y = float(s["yield"])
        r = price(flows, settle, y, bond.day_count, bond.frequency)
        solved = solve_yield(flows, settle, r.clean, bond.day_count, bond.frequency)
        rk = risk(flows, settle, solved.ytm, bond.day_count, bond.frequency)
        remaining = sum(1 for cf in flows if cf.accrual_end > settle)
        print(f"{bond.id:<5}{s['settlement']:<12}{y:>8.4%}{r.clean:>12.6f}"
              f"{r.accrued:>10.6f}{r.dirty:>12.6f}{solved.ytm:>17.8%}"
              f"{rk.macaulay:>8.4f}{rk.modified:>8.4f}{rk.convexity:>9.4f}{rk.dv01:>9.5f}  {remaining}/{len(flows)}")
        if show_schedule:
            for cf in flows:
                print(f"    pay {cf.payment_date}  accrual {cf.accrual_start}..{cf.accrual_end}"
                      f"  coupon {cf.coupon:9.4f}  principal {cf.principal:7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
