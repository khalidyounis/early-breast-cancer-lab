"""Before you run a test: can it prove anything?

For a planned paired comparison of two models on the same people, this answers:
  - the chance of showing the gain with a 95% interval above zero (power),
  - the chance of passing a point-estimate gate such as "+0.020 AUC",
  - the chance of passing that gate by luck when the true gain is zero,
  - how many cases are needed for an 80% chance.

Examples
  python -m evallab.power auc --cases 283 --gain 0.02 --spread 0.15 --gate 0.02
  python -m evallab.power auc --cases 283 --gain 0.02 --from-interval -0.004 0.031 --measured-on 283
  python -m evallab.power sens --cases 99 --gain 0.05 --disagree 0.15

"spread" is how much two models disagree about the same cases: the standard error of the paired AUC
difference times the square root of the number of cases. Measure it from a comparison you already ran
(--from-interval takes that comparison's 95% interval and its number of cases). Rough guide: about 0.03
for two nested models that agree closely, 0.10 to 0.15 for two different strong models, above 0.20 for
models that share little.
"""
import argparse
import math


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def spread_from_interval(low, high, cases):
    return (high - low) / 3.92 * math.sqrt(cases)


def summary(per_case_sd, cases, gain, gate=None):
    se = per_case_sd / math.sqrt(cases)
    return {
        "se": se,
        "power": phi(gain / se - 1.96),
        "reach_gate": phi((gain - gate) / se) if gate is not None else None,
        "gate_by_luck": phi(-gate / se) if gate is not None else None,
        "cases_for_80": math.ceil((2.80 * per_case_sd / gain) ** 2) if gain > 0 else None,
    }


def report(per_case_sd, cases, gain, gate, unit):
    r = summary(per_case_sd, cases, gain, gate)
    se = r["se"]
    print(f"  standard error of the difference with {cases} cases: {se:.4f} {unit}  (95% interval about +/- {1.96 * se:.4f})")
    print(f"  true gain assumed: {gain:+.4f}")
    print(f"  chance the 95% interval ends up above zero: {100 * r['power']:.0f}%")
    if gate is not None:
        print(f"  chance the measured gain reaches the gate of {gate:+.4f}: {100 * r['reach_gate']:.0f}%")
        print(f"  chance of reaching that gate by luck if the true gain is zero: {100 * r['gate_by_luck']:.0f}%")
    if r["cases_for_80"]:
        print(f"  cases needed for an 80% chance of an interval above zero: about {r['cases_for_80']:,}")
    ratio = gain / se
    verdict = "this test can settle it" if ratio >= 2.8 else "borderline: a real gain would often go unconfirmed" if ratio >= 1.5 else "this test can only catch a clear failure; it cannot prove a gain of this size"
    print("  verdict:", verdict)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("auc")
    a.add_argument("--cases", type=int, required=True)
    a.add_argument("--gain", type=float, required=True)
    a.add_argument("--gate", type=float)
    a.add_argument("--spread", type=float)
    a.add_argument("--from-interval", type=float, nargs=2, metavar=("LOW", "HIGH"))
    a.add_argument("--measured-on", type=int, help="number of cases behind --from-interval")
    s = sub.add_parser("sens")
    s.add_argument("--cases", type=int, required=True)
    s.add_argument("--gain", type=float, required=True)
    s.add_argument("--disagree", type=float, required=True, help="share of cases the two models disagree on")
    s.add_argument("--gate", type=float)
    x = ap.parse_args(argv)
    if x.cmd == "auc":
        if x.spread is None:
            if not x.from_interval or not x.measured_on:
                ap.error("give --spread, or --from-interval LOW HIGH with --measured-on N")
            x.spread = spread_from_interval(*x.from_interval, x.measured_on)
        print(f"Paired AUC comparison, spread {x.spread:.3f}")
        report(x.spread, x.cases, x.gain, x.gate, "AUC")
    else:
        if x.disagree < abs(x.gain):
            raise SystemExit("the disagreement share cannot be smaller than the gain")
        sd = math.sqrt(x.disagree - x.gain ** 2)
        print(f"Paired sensitivity comparison, models disagree on {100 * x.disagree:.0f}% of cases")
        report(sd, x.cases, x.gain, x.gate, "(share of cases found)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
