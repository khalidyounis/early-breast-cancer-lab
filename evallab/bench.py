"""Idea bench: compare a new score with one or more baselines, and keep count of every look.

  python -m evallab.bench --table exams.csv --name "my idea" --score-col my_score \
      --baseline model_a model_b --strata site year --predict "about +0.01 over model_a, 30% odds"
  python -m evallab.bench --table exams.csv --name "my idea" --scores my_scores.csv --baseline model_a --predict "..."
  python -m evallab.bench --table exams.csv --name "my idea" --score-col my_score --baseline model_a --predict "..." --confirm
  python -m evallab.bench --looks

The table has one row per exam with at least these columns:
  exam    exam identifier
  person  person identifier (one person may have many exams)
  case    1 = case exam, 0 = control exam

How it keeps a project honest
  - People are split in two by a fixed hash of the person identifier: an EXPLORE half and a CONFIRM half.
    Ideas are screened on the explore half. Every look is counted and written to a log.
  - An idea may be scored on the confirm half ONCE (by name). A second attempt is refused.
  - You must write what you expect (--predict) before the look. It is stored next to the result.
  - With --strata, each case exam is compared only with control exams of the same stratum (for example the
    same site and year), so a score cannot win by reading the site or the year.
  - Intervals come from paired draws of whole people, so repeat exams of one person stay together and the
    idea and the baseline are always compared on the same draw.
"""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import pandas as pd

SPLIT_KEY = "evallab-v1"


def half_of(person, key=SPLIT_KEY):
    """'explore' or 'confirm', fixed by a hash of the person identifier."""
    return "explore" if int(hashlib.sha256(f"{key}|{person}".encode()).hexdigest(), 16) % 2 == 0 else "confirm"


def load(path, key=SPLIT_KEY):
    table = pd.read_csv(path)
    for col in ("exam", "person", "case"):
        if col not in table.columns:
            raise SystemExit(f"the table needs a column named '{col}'")
    table["exam"] = table["exam"].astype(str)
    table["half"] = [half_of(p, key) for p in table["person"]]
    return table


def operating_point(tp, fn, fp, tn):
    n = max(1, tp + fn + fp + tn)
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    npv = tn / max(1, tn + fn)
    acc = (tp + tn) / n
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kappa = (acc - chance) / max(1e-9, 1 - chance)
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    return dict(sensitivity=sens, specificity=spec, precision=prec, npv=npv, accuracy=acc, f1=f1, kappa=kappa, mcc=mcc)


def evaluate(table, scores, strata=None, draws=2000, min_controls=20, seed=12345):
    """Stratified AUC for every score, with paired bootstrap draws of people.

    table   one row per exam: person, case, and the strata columns
    scores  dict name -> array aligned with the table
    Returns dict name -> {"auc", "boot" (one value per draw), "cases", "at90"}.
    """
    person = table["person"].values
    case = table["case"].values == 1
    control = ~case
    stratum = table[list(strata)].astype(str).agg("|".join, axis=1).values if strata else np.full(len(table), "all")

    # draw whole people, separately among people who ever have a case exam and those who never do
    people, person_index = np.unique(person, return_inverse=True)
    ever_case = np.zeros(len(people), bool)
    ever_case[person_index[case]] = True
    rng = np.random.default_rng(seed)
    weight = np.zeros((draws, len(people)), np.float32)
    for group in (True, False):
        idx = np.flatnonzero(ever_case == group)
        if len(idx) == 0:
            continue
        pick = rng.integers(0, len(idx), (draws, len(idx)))
        for d in range(draws):
            weight[d, idx] = np.bincount(pick[d], minlength=len(idx))
    exam_weight = weight[:, person_index]

    out = {}
    for name, s in scores.items():
        s = np.asarray(s, float)
        num = np.zeros(draws)
        den = np.zeros(draws)
        won = 0.0
        used = 0
        tp = fn = fp = tn = 0
        for st in np.unique(stratum[case]):
            ci = np.flatnonzero(case & (stratum == st))
            ki = np.flatnonzero(control & (stratum == st))
            if len(ki) < min_controls:
                continue
            # wins[c, k] = 1 if case c scores above control k, one half for a tie
            wins = ((s[ki][None, :] < s[ci][:, None]) + 0.5 * (s[ki][None, :] == s[ci][:, None])).astype(np.float32)
            won += wins.mean(1).sum()
            used += len(ci)
            wk = exam_weight[:, ki]
            total = wk.sum(1)
            ok = total > 0
            per_case = np.where(ok[:, None], (wk @ wins.T) / np.maximum(total, 1e-9)[:, None], 0.0)
            wc = exam_weight[:, ci] * ok[:, None]
            num += (wc * per_case).sum(1)
            den += wc.sum(1)
            threshold = np.quantile(s[ki], 0.90)
            tp += int((s[ci] > threshold).sum())
            fn += int((s[ci] <= threshold).sum())
            fp += int((s[ki] > threshold).sum())
            tn += int((s[ki] <= threshold).sum())
        out[name] = {
            "auc": won / used if used else float("nan"),
            "boot": np.where(den > 0, num / np.maximum(den, 1e-9), np.nan),
            "cases": used,
            "at90": operating_point(tp, fn, fp, tn),
        }
    return out


def interval(values):
    return [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]


def read_log(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", help="CSV with one row per exam")
    ap.add_argument("--name", help="name of the idea (the confirm half is used once per name)")
    ap.add_argument("--score-col", help="column of the table holding the idea's score")
    ap.add_argument("--scores", help="CSV with columns exam, score (exams without a score are left out)")
    ap.add_argument("--baseline", nargs="+", help="one or more columns of the table to compare against")
    ap.add_argument("--strata", nargs="*", default=[], help="columns; cases are compared with controls of the same stratum")
    ap.add_argument("--where", help="optional pandas query choosing the CASE exams of interest, e.g. \"years_before >= 3\"")
    ap.add_argument("--predict", help="what you expect to see, written BEFORE the look")
    ap.add_argument("--confirm", action="store_true", help="score on the held-back half (once per idea name)")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--min-controls", type=int, default=20)
    ap.add_argument("--log", default="bench_log.jsonl")
    ap.add_argument("--split-key", default=SPLIT_KEY)
    ap.add_argument("--looks", action="store_true", help="show how many looks have been taken")
    x = ap.parse_args(argv)

    log = read_log(x.log)
    if x.looks:
        n_explore = sum(l["part"] == "explore" for l in log)
        print(f"looks so far: {len(log)} ({n_explore} explore, {len(log) - n_explore} confirm)")
        for l in log[-25:]:
            gains = "  ".join(f"vs {b} {g['gain']:+.4f} [{g['interval'][0]:+.4f}, {g['interval'][1]:+.4f}]" for b, g in l["gains"].items())
            print(f"  {l['time']}  {l['part']:8s} {l['name'][:40]:40s} {gains}")
            print(f"      predicted beforehand: {l['predict']}")
        return 0
    if not x.table or not x.name or not x.baseline or not (x.score_col or x.scores):
        ap.error("give --table, --name, --baseline and one of --score-col or --scores")
    if not x.predict:
        ap.error('write down what you expect first: --predict "..." (a number or a direction, and the odds)')
    part = "confirm" if x.confirm else "explore"
    if part == "confirm" and any(l["part"] == "confirm" and l["name"] == x.name for l in log):
        raise SystemExit(f"'{x.name}' has already been scored on the confirm half. It is scored once.")

    table = load(x.table, x.split_key)
    if x.score_col:
        idea = table[x.score_col].astype(float).values
    else:
        given = pd.read_csv(x.scores)
        lookup = dict(zip(given["exam"].astype(str), given["score"]))
        idea = np.array([lookup.get(e, np.nan) for e in table["exam"]], float)
    keep = np.isfinite(idea) & (table["half"].values == part)
    if x.where:
        chosen = np.zeros(len(table), bool)
        chosen[table.query(x.where).index] = True
        keep &= chosen | (table["case"].values == 0)
    part_table = table[keep].reset_index(drop=True)
    scores = {b: table[b].astype(float).values[keep] for b in x.baseline}
    scores[x.name] = idea[keep]

    started = time.time()
    result = evaluate(part_table, scores, x.strata, x.draws, x.min_controls)
    mine = result[x.name]
    print(f"IDEA: {x.name}   part: {part.upper()}   exams {len(part_table):,}   case exams used {mine['cases']}   draws {x.draws}   {time.time() - started:.0f} s")
    if mine["cases"] == 0:
        raise SystemExit("no case exam has enough controls in its stratum; nothing to report")
    gains = {}
    for b in x.baseline:
        diff = interval(mine["boot"] - result[b]["boot"])
        gains[b] = {"gain": round(mine["auc"] - result[b]["auc"], 4), "interval": [round(v, 4) for v in diff]}
        print(f"  {b:24s} AUC {result[b]['auc']:.4f} | idea {mine['auc']:.4f} | gain {gains[b]['gain']:+.4f} [{diff[0]:+.4f}, {diff[1]:+.4f}]")
    print("\nAt 90% specificity within stratum:")
    for name in [x.name] + x.baseline:
        o = result[name]["at90"]
        print(f"  {name[:24]:24s} sens {o['sensitivity']:.3f}  spec {o['specificity']:.3f}  precision {o['precision']:.3f}  NPV {o['npv']:.3f}  accuracy {o['accuracy']:.3f}  F1 {o['f1']:.3f}  kappa {o['kappa']:.3f}  MCC {o['mcc']:.3f}")
    first = gains[x.baseline[0]]["interval"]
    se = (first[1] - first[0]) / 3.92
    print(f"\nStandard error of the gain here: {se:.4f}. A measured gain needs to be about {1.96 * se:+.4f} or more for its interval to clear zero.")
    if part == "explore":
        n = sum(l["part"] == "explore" for l in log) + 1
        print(f"This is explore look number {n}. With {n} looks, the chance that at least one shows an interval above zero by luck alone is about {100 * (1 - 0.975 ** n):.0f}%. Only the confirm half can settle an idea.")
    record = {"time": time.strftime("%Y-%m-%d %H:%M"), "name": x.name, "part": part, "cases": mine["cases"], "idea": round(mine["auc"], 4), "gains": gains, "where": x.where, "strata": x.strata, "predict": x.predict}
    with open(x.log, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
