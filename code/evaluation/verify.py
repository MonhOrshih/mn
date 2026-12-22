"""Check the published metrics using only Python's standard library.

By default verify all six archived runs. Use --predictions FILE to score one
new run. The primary 18,917 pairs use the two-class MonTree test set. Its
positive-only revision shares IDs and is evaluated separately for recall.
"""
import argparse
import csv
import gzip
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = ("paws", "mn60k", "montree")
SPLITS = ("dev", *TEST, "mt_new")
METHODS = ("word_dice", "word_tfidf", "char_tfidf")
SEEDS = (42, 43, 44)
COUNTS = {"dev": (3867, 3282), "paws": (4464, 3536), "mn60k": (3000, 3000),
          "montree": (71, 4846), "mt_new": (0, 4917)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def source_files(root):
    data = root / "data"
    return {"dev": data / "paws/validation.jsonl",
            **{s: data / s / "test.jsonl" for s in TEST},
            "mt_new": data / "montree_positive/test.jsonl"}


def index(rows, *cols):
    out = {}
    for row in rows:
        key = tuple(row[k] for k in cols)
        require(key not in out, f"Duplicate key {key}")
        out[key] = row
    return out


def check(row, expected):
    for key, value in expected.items():
        ok = (row[key] == value if isinstance(value, str) else
              math.isclose(float(row[key]), value, rel_tol=0, abs_tol=1e-9))
        require(ok, f"{key} differs from recomputed value {value} in {row}")


def counts(rows, pred):
    """Order the confusion matrix as TN, FP, FN, TP."""
    bins = [0] * 4
    for row in rows:
        y, p = int(row["label"]), int(row[pred])
        require(y in (0, 1) and p in (0, 1), f"Invalid class in {row}")
        bins[2*y + p] += 1
    return bins


def metrics(rows, pred):
    tn, fp, fn, tp = counts(rows, pred)
    require(tn+fp and fn+tp, "Both classes required for balanced metrics")
    return dict(N=len(rows), correct=tn+tp, TN=tn, FP=fp, FN=fn, TP=tp,
                ACC=100*(tn+tp)/len(rows),
                balanced_ACC=50*(tn/(tn+fp)+tp/(tp+fn)),
                positive_F1=200*tp/(2*tp+fp+fn),
                macro_F1=100*(tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn)))


def threshold(rows, method):
    """Maximize PAWS Dev accuracy, choosing the largest threshold on ties."""
    change = Counter()
    correct = 0
    for row in rows:
        positive = int(row["label"])
        correct += 1 - positive
        change[float(row[method + "_score"])] += 2*positive - 1
    best = correct, math.nextafter(max(change), math.inf)
    for value in sorted(change, reverse=True):
        correct += change[value]
        best = max(best, (correct, value))
    return best


def reference(root):
    """Cross-check baseline IDs and labels against any available text files."""
    data = list(read_csv(root / "results/predictions/baselines.csv"))
    by_id = index(data, "split", "id")
    require({r["split"] for r in data} == set(SPLITS), "Unexpected baseline splits")
    groups = {s: [r for r in data if r["split"] == s] for s in SPLITS}
    for split, path in source_files(root).items():
        labels = Counter(r["label"] for r in groups[split])
        n0, n1 = COUNTS[split]
        require(labels == Counter({"0": n0, "1": n1}), f"Wrong counts in {split}")
        if path.exists():
            expected = index(read_jsonl(path), "id")
            found = {(r["id"],): int(r["label"]) for r in groups[split]}
            require(found == {i: r["label"] for i, r in expected.items()},
                    f"ID or label mismatch in {path}")
    groups["pooled"] = [r for s in TEST for r in groups[s]]
    return groups, by_id


def check_baselines(root, groups):
    cuts = index(read_csv(root / "results/baseline_thresholds.csv"), "method")
    table = index(read_csv(root / "results/baseline_metrics.csv"), "method", "split")
    for method, target in zip(METHODS, (4917, 4917, 4587)):
        hits, cut = threshold(groups["dev"], method)
        check(cuts.pop((method,)), dict(threshold=cut, dev_n=len(groups["dev"]), dev_correct=hits))
        for split in SPLITS:
            for r in groups[split]:
                score = float(r[method + "_score"])
                require(0 <= score <= 1 and int(r[method]) == (score >= cut),
                        f"Score or label mismatch in {method} {split} {r['id']}")
        for split in ("dev", *TEST, "pooled"):
            check(table.pop((method, split)), metrics(groups[split], method))
        tp = counts(groups["mt_new"], method)[3]
        require(tp == target, f"Wrong positive-only recall in {method}")
        print(f"{method}  ACC {metrics(groups['pooled'], method)['ACC']:.4f}%"
              f"  supplementary recall {tp}/{len(groups['mt_new'])}")
    require(not table and not cuts, "Unexpected baseline metrics or thresholds")


def score(path, gold, splits=TEST):
    rows = list(read_csv(path))
    found = index(rows, "source", "id")
    require(found.keys() == gold.keys(), f"Missing or unexpected test IDs in {path}")
    for key, row in found.items():
        require(row["label"] == gold[key]["label"], f"Label mismatch in {path} {key}")
    for split in (*splits, "pooled"):
        sub = rows if split == "pooled" else [r for r in rows if r["source"] == split]
        m = metrics(sub, "prediction")
        yield split, dict(rows=m["N"], correct=m["correct"], accuracy_pct=m["ACC"],
                          positive_f1_pct=m["positive_F1"], macro_f1_pct=m["macro_F1"],
                          true_negative=m["TN"], false_positive=m["FP"],
                          false_negative=m["FN"], true_positive=m["TP"])


def verify_seeds(folder, gold):
    scores = index(read_csv(folder / "seed_scores.csv"), "model", "seed", "split")
    summary = index(read_csv(folder / "seed_summary.csv"), "model", "split")
    for model in ("xlmr", "mbert"):
        runs = []
        for seed in SEEDS:
            path = folder / "predictions" / f"{model}_seed{seed}.csv"
            run = dict(score(path, gold))
            for split, result in run.items():
                check(scores.pop((model, str(seed), split)), result)
            runs.append(run)
        for split in (*TEST, "pooled"):
            stats = dict(rows=runs[0][split]["rows"], seeds="|".join(map(str, SEEDS)))
            for metric in ("correct", "accuracy_pct", "positive_f1_pct", "macro_f1_pct"):
                values = [r[split][metric] for r in runs]
                stats[metric + "_mean"] = statistics.mean(values)
                stats[metric + "_sample_sd"] = statistics.stdev(values)
            check(summary.pop((model, split)), stats)
            print(f"{model} {split}  ACC {stats['accuracy_pct_mean']:.4f}%"
                  f"  sample SD {stats['accuracy_pct_sample_sd']:.4f}")
    require(not scores and not summary, "Unexpected seed scores or summaries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--predictions", type=Path, help="One fresh .csv or .csv.gz")
    parser.add_argument("--public-only", action="store_true",
                        help="Score a new PAWS + MN60k run on 14,000 rows")
    args = parser.parse_args()
    if args.public_only and not args.predictions:
        parser.error("--public-only requires --predictions FILE")
    groups, by_id = reference(args.root)
    splits = ("paws", "mn60k") if args.public_only else TEST
    gold = {k: v for k, v in by_id.items() if k[0] in splits}
    if args.predictions:
        print(json.dumps(dict(score(args.predictions, gold, splits)), indent=2))
    else:
        check_baselines(args.root, groups)
        verify_seeds(args.root / "results", gold)
        print("Verified all 6 runs, 24 scores, 8 seed summaries and 3 baselines.")


if __name__ == "__main__":
    main()
