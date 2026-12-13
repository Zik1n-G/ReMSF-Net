"""Ungated AF readout and retrospective empirical ROC analysis."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(values):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected three finite seed estimates")
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}


def curve(labels, scores):
    """Return the empty call set and every complete descending tie group."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("Expected aligned finite score and label vectors")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Labels must be binary with both classes present")
    order = np.argsort(-s, kind="stable")
    s = s[order]
    end = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    tp = np.r_[0, np.cumsum(y[order], dtype=np.int64)[end]]
    fp = np.r_[0, end + 1] - tp
    return np.r_[np.inf, s[end]], tp, fp


def evaluate(labels, scores, k=None):
    thresholds, tp, fp = curve(labels, scores)
    positives, negatives = int(tp[-1]), int(fp[-1])
    if k is None:
        i = int(np.count_nonzero(thresholds >= 0)) - 1
        threshold = 0.0
    else:
        if type(k) is not int or not 0 <= k <= 1000:
            raise ValueError("Specificity must be an integer per thousand")
        cap = (1000 - k) * negatives // 1000
        # Cumulative TP is monotone. The last feasible group maximizes
        # TP and then FP, including any trailing negative-only groups.
        i = int(np.searchsorted(fp, cap, side="right")) - 1
        threshold = float(thresholds[i]) if i else None
    a, b = int(tp[i]), int(fp[i])
    result = dict(threshold=threshold, tp=a, fp=b, fn=positives-a, tn=negatives-b,
                  se_pct=100*a/positives, sp_pct=100*(negatives-b)/negatives,
                  f1_pct=200*a/(positives+a+b))
    if k is None:
        # Half credit for positive-negative pairs tied in rank.
        result["auroc"] = float(np.inner(np.diff(fp), tp[1:]+tp[:-1])) / (2*positives*negatives)
        result["ap"] = float(np.inner(np.diff(tp), tp[1:]/(tp[1:]+fp[1:]))) / positives
    else:
        result["fp_cap"] = cap
        for name, j in [("last_group", i), ("next_group", i+1)]:
            result[name] = None
            if 0 < j < len(tp):
                result[name] = [int(tp[j]-tp[j-1]), int(fp[j]-fp[j-1])]
    return result


def readout(path, targets):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        if len(header) != 4 or header[0] != "label" or len(set(header)) != 4 or not all(header):
            raise ValueError("Expected label followed by three distinct seed names")
        data = np.array(list(rows), dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError("Expected four columns per row")
    result = {}
    for target in [None, *targets]:
        k = target["specificity_per_1000"] if target else None
        key = target["method"] if target else "fixed"
        seeds = {seed: evaluate(data[:, 0], data[:, col], k)
                 for col, seed in enumerate(header[1:], 1)}
        fields = ["se_pct", "sp_pct", "f1_pct"]
        if not target:
            fields.extend(["auroc", "ap"])
        stats = {f: summarize([v[f] for v in seeds.values()]) for f in fields}
        result[key] = {"seeds": seeds, "summary": stats}
        if target:
            result[key]["floor_per_1000"] = k
            result[key]["se_difference_pp"] = stats["se_pct"]["mean"] - target["sensitivity_pct"]
    return result


def compare(path):
    """S5B uses matched pre-gate window metrics, in native units."""
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups.setdefault(row["cohort"], {})
            seed = row["seed"]
            if not seed or seed in group:
                raise ValueError("Missing or duplicate cohort/seed key")
            group[seed] = {f: float(row[f]) for f in
                           ("auroc_fp32", "auroc_int8", "ap_fp32", "ap_int8")}
            if not all(0 <= x <= 1 for x in group[seed].values()):
                raise ValueError("Ranking metrics must be fractions in [0, 1]")
    if not groups:
        raise ValueError("Empty comparison table")
    keys = set(next(iter(groups.values())))
    out = {}
    for cohort, group in groups.items():
        if not cohort or set(group) != keys:
            raise ValueError("Provide matching seed identifiers for all cohorts")
        out[cohort] = {}
        for metric in ("auroc", "ap"):
            fp = np.array([r[metric+"_fp32"] for r in group.values()])
            q = np.array([r[metric+"_int8"] for r in group.values()])
            out[cohort][metric] = {"fp32": summarize(fp), "int8": summarize(q),
                                   "int8_minus_fp32": summarize(q-fp)}
    return out


def self_test():
    y = [1, 0, 1, 0, 0, 0]
    s = [1, 0, 0, -1, -2, -3]
    fixed = evaluate(y, s)
    assert (fixed["tp"], fixed["fp"], fixed["auroc"]) == (2, 1, 0.9375)
    assert np.isclose(fixed["ap"], (1+2/3)/2)
    assert evaluate(y, s, 1000)["tp"] == 1
    assert evaluate([0, 1], [2, 2], 900)["threshold"] is None
    assert evaluate(y, s, 750)["last_group"] == [1, 1]
    assert evaluate(y, s, 500)["threshold"] == -1
    assert evaluate(y, s, 0)["fp"] == 4
    assert evaluate([0, 1], [1, np.nextafter(1., 2.)], 1000)["tp"] == 1
    assert evaluate([1]+[0]*111, np.arange(112), 991)["fp_cap"] == 0
    assert evaluate([1]+[0]*112, np.arange(113), 991)["fp_cap"] == 1
    assert summarize([1, 2, 3]) == {"mean": 2.0, "sd": 1.0}
    print("PASS: fixed cutoff, AUROC/AP, ties, FP caps, ROC plateaus, float64, 3-seed sample SD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--cohort")
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        if not __debug__:
            parser.error("Run self-test without Python optimization flags")
        self_test()
        return
    if not (args.scores or args.comparison) or not args.output:
        parser.error("Supply --scores and/or --comparison, plus --output")
    result = {}
    if args.scores:
        if not (args.cohort and args.targets):
            parser.error("--scores requires --cohort and --targets")
        papers = json.loads(args.targets.read_text(encoding="utf-8"))
        targets = [t for p in papers for t in p["targets"] if t["cohort"] == args.cohort]
        if not targets:
            parser.error("No published target for this cohort")
        result["cohort"] = args.cohort
        result["IV_and_S5A"] = readout(args.scores, targets)
    if args.comparison:
        result["S5B"] = compare(args.comparison)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
