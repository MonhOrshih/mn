"""Check all English test predictions against the published aggregates."""
from pathlib import Path
from collections import Counter
import csv
import gzip

root = Path(__file__).resolve().parent
with gzip.open(root / "test_predictions.csv.gz", "rt", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
if len(rows) != 8000 or len({r["id"] for r in rows}) != 8000:
    raise ValueError("Unexpected English test IDs")
with open(root / "comparison.csv", encoding="utf-8", newline="") as f:
    scores = {r["model"]: r for r in csv.DictReader(f)}
for name, key in (("mBERT","mbert"), ("XLM-R-base","xlmr"), ("EmbeddingGemma 2","gemma")):
    cells = Counter()
    for r in rows:
        pred = int(r[key + "_prediction"])
        if pred != (float(r[key + "_logit1"]) > float(r[key + "_logit0"])):
            raise ValueError(r["id"])
        cells[int(r["label"]), pred] += 1
    expected = scores[name]
    correct = cells[0,0] + cells[1,1]
    if [int(expected[k]) for k in ("tn","fp","fn","tp")] != [cells[0,0],cells[0,1],cells[1,0],cells[1,1]]:
        raise ValueError(name)
    if correct != int(expected["correct"]) or abs(100*correct/len(rows)-float(expected["accuracy_pct"])) > 1e-10:
        raise ValueError(name)
    print(name, correct, "/", len(rows))
