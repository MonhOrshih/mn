"""Count public rule IDs and check the recorded permutation without sentence texts."""
from collections import Counter
from pathlib import Path
import csv
import gzip
import json

root = Path(__file__).resolve().parent
with gzip.open(root / "pair_index.csv.gz", "rt", encoding="utf-8", newline="") as f:
    pairs = list(csv.DictReader(f))
with open(root / "rule_counts.csv", encoding="utf-8", newline="") as f:
    expected = {r["rule_id"]: int(r["occurrences"]) for r in csv.DictReader(f)}
meta = json.loads((root / "sources.json").read_text(encoding="utf-8"))
observed = Counter(k for r in pairs for k in r["rule_ids"].split())
if observed != Counter(expected) or len(observed) != meta["distinct_rules_used"]:
    raise ValueError("Rule totals")
if len(pairs) != meta["rows"] or len({r["source_id"] for r in pairs}) != meta["source_count"]:
    raise ValueError("Source totals")
if sum(bool(r["rule_ids"]) for r in pairs) != meta["rows_with_rule"] or len(expected) != meta["all_rule_files"]:
    raise ValueError("Rule coverage")
example = json.loads((root / "P537.json").read_text(encoding="utf-8"))
r = pairs[example["source_line"]-1]
if (r["source_id"],r["rule_ids"]) != (example["source_id"],example["rule_id"]):
    raise ValueError("P537 index")
# P537 moves the third token before the initial two-token object in this example.
src = list(range(1, len(example["positions"])+1))
moved = src[2:3] + src[:2] + src[3:]
if moved != example["positions"]:
    raise ValueError("P537 permutation")
print(len(pairs), "rows,", len(observed), "distinct rule IDs,", r["source_id"], moved)
