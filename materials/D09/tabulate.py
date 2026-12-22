"""Count human scores per original class, corpus and historical split."""
from collections import Counter
from pathlib import Path
import json

items = json.loads(Path(__file__).with_name("ratings.json").read_text("utf-8"))
if len(items) != 100 or len({x["pair_id"] for x in items}) != 100:
    raise ValueError("Unexpected sample")
for field in ["original_label", "dataset", "split"]:
    print(field, "n", "score0", "score1", "score2", "score3", "score4", "score5")
    for k in sorted({x[field] for x in items}):
        counts = Counter(x["rating"] for x in items if x[field]==k)
        if set(counts) - set(range(6)):
            raise ValueError("Unexpected score")
        print(k, sum(counts.values()), *[counts[i] for i in range(6)])
