"""Is a score winning for the right reason, or reading the machine?

Give it a table with one row per exam: an outcome column (1 = case, 0 = control), a score column, and one
or more "nuisance" columns that should not matter (machine, image size, year, site, folder ...).
It reports:
  1. the score's AUC,
  2. how well the nuisance columns ALONE separate cases from controls (cross-fitted, so it is honest),
  3. the score's AUC when cases are compared only with controls from the same nuisance group,
  4. how much of the score is explained by the nuisance groups.
A large "nuisance alone" AUC, or a clear drop inside groups, means the result may be a shortcut.

Example
  python -m evallab.shortcut table.csv --outcome case --score my_score --nuisance machine image_size year
"""
import argparse
import hashlib

import numpy as np
import pandas as pd


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.r_[pos, neg]).rank().values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def check(table, outcome, score, nuisance, min_controls=20):
    """Returns the four readings and a list of warnings."""
    table = table.dropna(subset=[outcome, score])
    y = table[outcome].astype(int).values
    s = table[score].astype(float).values
    group = table[list(nuisance)].astype(str).agg(" | ".join, axis=1).values
    n_cases = int(y.sum())
    overall = auc(s[y == 1], s[y == 0])

    # nuisance alone: the case rate of the exam's group, estimated on the other four fifths
    fold = np.array([int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 5 for i in range(len(table))])
    rate = np.zeros(len(table))
    base = y.mean()
    for f in range(5):
        train = fold != f
        counts = pd.DataFrame({"g": group[train], "y": y[train]}).groupby("g").y.agg(["sum", "count"])
        smoothed = {k: (v["sum"] + base) / (v["count"] + 1) for k, v in counts.iterrows()}
        rate[~train] = [smoothed.get(k, base) for k in group[~train]]
    nuisance_alone = auc(rate[y == 1], rate[y == 0])

    num = den = 0.0
    used = skipped = 0
    for k in sorted(set(group)):
        m = group == k
        pos, neg = s[m & (y == 1)], s[m & (y == 0)]
        if len(pos) == 0:
            continue
        if len(neg) < min_controls:
            skipped += len(pos)
            continue
        num += auc(pos, neg) * len(pos)
        den += len(pos)
        used += len(pos)
    inside = num / den if den else float("nan")

    group_mean = pd.Series(s).groupby(group).transform("mean").values
    explained = float(((group_mean - s.mean()) ** 2).sum() / max(1e-12, ((s - s.mean()) ** 2).sum()))

    flags = []
    if nuisance_alone >= 0.60:
        flags.append(f"the nuisance columns alone reach {nuisance_alone:.2f}: cases and controls differ in something that is not the image content")
    if not np.isnan(inside) and overall - inside >= 0.02:
        flags.append(f"the score loses {overall - inside:.3f} AUC when compared inside groups: part of its result comes from the groups")
    if used < 0.8 * n_cases:
        flags.append("fewer than 80% of cases have same-group controls: the within-group figure covers only part of the data")
    return {"auc": overall, "nuisance_alone": nuisance_alone, "inside_groups": inside, "explained": explained, "cases_used": used, "cases_skipped": skipped, "groups": len(set(group)), "flags": flags}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--outcome", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--nuisance", nargs="+", required=True)
    ap.add_argument("--min-controls", type=int, default=20)
    x = ap.parse_args(argv)
    r = check(pd.read_csv(x.table), x.outcome, x.score, x.nuisance, x.min_controls)
    print(f"nuisance groups: {r['groups']} from {x.nuisance}")
    print(f"1. score AUC, everyone:                               {r['auc']:.4f}")
    print(f"2. nuisance columns alone (cross-fitted):             {r['nuisance_alone']:.4f}   (0.50 = they carry nothing)")
    print(f"3. score AUC inside nuisance groups (case-weighted):  {r['inside_groups']:.4f}   ({r['cases_used']:,} cases used, {r['cases_skipped']:,} in groups with under {x.min_controls} controls)")
    print(f"4. share of the score explained by the groups:        {100 * r['explained']:.1f}%")
    print("\nverdict:", "no sign of a shortcut in these columns" if not r["flags"] else "CHECK - " + "; ".join(r["flags"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
