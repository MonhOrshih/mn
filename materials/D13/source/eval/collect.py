"""Run python collect.py ROOT [--complete] on ROOT/seed42/evaluation/... etc.

Recalculate metrics from archived predictions. Summary SD is across the three
seeds (ddof=1), in percentage points for percentage metrics. F1 uses class 1.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile

MIX = "paws_montree_mn60k"
MODELS = ("xlmr", "mbert")
SEEDS = (42, 43, 44)
SIZES = dict(paws=8000, mn60k=6000, montree=4917, pooled=18917)
METRICS = ("correct", "accuracy_pct", "positive_f1_pct", "macro_f1_pct")


def scores(matrix):
    tn, fp, fn, tp = matrix
    total = sum(matrix)
    f1 = lambda n: 200 * n / (2 * n + fp + fn) if 2 * n + fp + fn else 0.0
    return dict(rows=total, correct=tn + tp, accuracy_pct=100 * (tn + tp) / total,
                positive_f1_pct=f1(tp), macro_f1_pct=(f1(tn) + f1(tp)) / 2,
                true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp)


def verify(path, model, seed, sizes=SIZES, policy="aligned"):
    report = json.loads(path.read_bytes())
    cp = report["checkpoint"]
    n = 157943 - sizes["pooled"]
    if ((cp["model"], cp["seed"], cp["dataset"], cp["epochs"], cp["train_rows"],
         cp["steps_completed"], report["split_policy"], report["truncated_rows"], report["rows"])
            != (model, seed, MIX, 5, n, 5 * math.ceil(n / 64), policy, 0, sizes["pooled"])):
        raise ValueError(f"Unexpected training or evaluation metadata: {path}")
    pred = path.with_name("predictions.csv.gz")
    if hashlib.sha256(pred.read_bytes()).hexdigest() != report["predictions_sha256"]:
        raise ValueError(f"Corrupt predictions: {pred}")
    counts = {s: [0, 0, 0, 0] for s in sizes}
    pairs = {}
    with gzip.open(pred, "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["source"], row["id"]
            label, guess = int(row["label"]), int(row["prediction"])
            a, b = float(row["logit0"]), float(row["logit1"])
            if (key in pairs or label not in (0, 1) or not math.isfinite(a) or not math.isfinite(b)
                    or guess != int(b > a) or key[0] == "pooled"):
                raise ValueError(f"Invalid prediction {key}: {pred}")
            pairs[key] = (row["pair_sha256"], label)
            for split in (key[0], "pooled"):
                counts[split][2 * label + guess] += 1
    reference = {s["test"]: s for s in report["scores"]}
    rows = []
    for split, size in sizes.items():
        calc = scores(counts[split])
        if calc["rows"] != size or any(not math.isclose(v, reference[split][k], abs_tol=1e-8)
                                       for k, v in calc.items()):
            raise ValueError(f"Score mismatch for {split}: {path}")
        rows.append(dict(model=model, seed=seed, split=split, **calc))
    identity = cp["train_sha256"], report["test_sha256"], report["split_manifest_sha256"], pairs
    return rows, identity, cp["model_sha256"]


def summarize(rows, sizes=SIZES):
    for model in MODELS:
        for split, n in sizes.items():
            block = [r for r in rows if r["model"] == model and r["split"] == split]
            if sorted(r["seed"] for r in block) != list(SEEDS):
                continue
            summary = dict(model=model, split=split, rows=n, seeds="42|43|44")
            for k in METRICS:
                values = [r[k] for r in block]
                summary[k + "_mean"] = statistics.mean(values)
                summary[k + "_sample_sd"] = statistics.stdev(values)
            yield summary


def write(path, rows, columns):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8-sig", newline="", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--complete", action="store_true", help="Require all six evaluations")
    args = parser.parse_args()
    rows, weights, identity = [], set(), None
    for model in MODELS:
        for seed in SEEDS:
            path = args.root / f"seed{seed}" / "evaluation" / model / MIX / "result.json"
            if not path.is_file():
                print(f"Pending: {model} seed {seed}")
                continue
            block, trial, sha = verify(path, model, seed)
            if sha in weights or (identity is not None and trial != identity):
                raise ValueError(f"Repeated weights or inconsistent train/test data: {path}")
            weights.add(sha)
            identity = trial
            rows.extend(block)
    if args.complete and len(weights) != len(MODELS) * len(SEEDS):
        parser.error("Six completed evaluations required")
    if not rows:
        print("No evaluations ready.")
        return
    summary = list(summarize(rows))
    fields = ["model", "split", "rows", "seeds"] + [
        k + suffix for k in METRICS for suffix in ("_mean", "_sample_sd")]
    write(args.root / "seed_scores.csv", rows, list(rows[0]))
    write(args.root / "seed_summary.csv", summary, fields)
    print(f"Verified {len(weights)}/6 runs, {len(rows)} scores, {len(summary)} summary rows.")


if __name__ == "__main__":
    main()
