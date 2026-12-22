"""Recompute the historical scores and exact paired comparisons using Python 3."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import math

HERE = Path(__file__).resolve().parent

def rows(name):
    reader = gzip.open if name.endswith(".gz") else open
    with reader(HERE / name, "rt", newline="", encoding="utf-8") as data:
        yield from csv.DictReader(data)

def check(ok, where):
    if not ok:
        raise ValueError(where)

def exact(b, c):
    n = b + c
    numerator = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * numerator / (1 << n))

def adjust(probabilities):
    corrected = [0.0] * len(probabilities)
    upper = 0.0
    for rank, index in enumerate(sorted(range(len(probabilities)), key=probabilities.__getitem__)):
        upper = max(upper, min(1.0, probabilities[index] * (len(probabilities) - rank)))
        corrected[index] = upper
    return corrected

def primary():
    index = {r["id"]: r for r in rows("test_index.csv.gz")}
    table = {r["id"]: r for r in rows("decisions.csv.gz")}
    runs = list(rows("runs.csv"))
    check(len(index) == len(table) == 19000 and table.keys() == index.keys(), "test IDs")
    check(len({r["column"] for r in runs}) == len(runs) == 42, "run IDs")
    grouped = defaultdict(list)
    for key, item in index.items():
        grouped[item["source"]].append(key)
        grouped["pooled"].append(key)
    scores = list(rows("scores.csv"))
    check(len(scores) == 168, "number of scores")
    seen = set()
    for row in scores:
        column = "e{epochs}_{model}_{train}".format(**row)
        ids = grouped[row["test"]]
        seen.add((column, row["test"]))
        cells = Counter((index[i]["label"], table[i][column]) for i in ids)
        tn, fp, fn, tp = [cells[tuple(p)] for p in ("00", "01", "10", "11")]
        check([int(row[k]) for k in ("true_negative", "false_positive", "false_negative", "true_positive")] ==
              [tn, fp, fn, tp], "confusion: " + column)
        check(int(row["rows"]) == len(ids) == tn + fp + fn + tp, column)
        check(int(row["correct"]) == tn + tp and
              abs(float(row["accuracy_pct"]) - 100 * (tn + tp) / len(ids)) < 1e-9, column)
    check(seen == {(r["column"], d) for r in runs for d in grouped}, "run/test keys")
    output = []
    designs = [("e5_mbert", "e5_xlmr")] + [("e3_" + m, "e5_" + m) for m in ("mbert", "xlmr", "gemma2")]
    for first, second in designs:
        a, b = [prefix + "_paws_montree_mn60k" for prefix in (first, second)]
        for test in ("pooled", "paws", "mn60k", "montree"):
            ids = grouped[test]
            counts = Counter((table[i][a] == index[i]["label"], table[i][b] == index[i]["label"]) for i in ids)
            left = counts[True, False]
            right = counts[False, True]
            output.append(dict(first=a, second=b, test=test, rows=len(ids), first_only=left,
                               second_only=right, second_minus_first_pp=100*(right-left)/len(ids),
                               p_exact=exact(left, right)))
    for row, p in zip(output, adjust([r["p_exact"] for r in output])):
        row["p_holm"] = p
    return output

def targeted():
    groups = defaultdict(list)
    bins = defaultdict(list)
    seen = set()
    for r in rows("targeted_predictions.csv.gz"):
        m, s, t = r["model"], r["split"], r["dataset"]
        key = m, s, r["id"]
        check(key not in seen, key)
        seen.add(key)
        for k in ("baseline", "candidate"):
            check((float(r[k+"_logit1"]) > float(r[k+"_logit0"])) == int(r[k+"_prediction"]), key)
        observation = (r["label"] == r["baseline_prediction"], r["label"] == r["candidate_prediction"])
        groups[m, s, t].append(observation)
        if s == "test":
            groups[m, s, "pooled"].append(observation)
            if r["shares_training_sentence"] == "0":
                groups[m, s, "unseen"].append(observation)
        if t == "paws":
            bins[m, s, r["paws_marker"], r["label"]].append(observation)
    check(len(seen) == 52298, "targeted pairs")
    validation = []
    for name, group in (("targeted_comparison.csv", groups), ("targeted_paws_overlap.csv", bins)):
        for row in rows(name):
            key = (row["model"], row["split"])
            key += (row["dataset"],) if "dataset" in row else (row["marker"], row["label"])
            results = group.pop(key)
            fixed, lost = results.count((False, True)), results.count((True, False))
            check([int(row[k]) for k in ("rows","baseline_correct","candidate_correct","fixed","regressed")] ==
                  [len(results),sum(a for a,b in results),sum(b for a,b in results),fixed,lost], key)
            if "p_exact" in row:
                check(math.isclose(float(row["p_exact"]), exact(fixed, lost), rel_tol=1e-10), key)
                if row["split"] == "validation":
                    validation.append((float(row["p_exact"]), float(row["p_holm"])))
        check(not group, name)
    check(len(validation) == 2 and all(math.isclose(v, p, rel_tol=1e-10) for (_,v),p in
          zip(validation, adjust([x for x,y in validation]))), "validation Holm adjustment")

if __name__ == "__main__":
    computed = primary()
    check([{k:str(v) for k,v in row.items()} for row in computed] == list(rows("mcnemar_holm.csv")), "McNemar")
    targeted()
    print("Verified 168 scores, 16 adjusted comparisons and 52,298 paired predictions.")
