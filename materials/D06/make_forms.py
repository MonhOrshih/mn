"""Regenerate two blind forms locally using the restricted original input."""
from pathlib import Path
import argparse
import json
import hashlib

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("candidates", type=Path, help="Original private candidates.jsonl")
parser.add_argument("output", type=Path, help="New private folder")
args = parser.parse_args()
spec = json.loads((base/"provenance.json").read_text("utf-8"))
raw = args.candidates.read_bytes()
if hashlib.sha256(raw).hexdigest() != spec["candidates_sha256"]:
    raise ValueError("Unexpected candidate corpus")
data = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines()]
pairs = [{k:r[k] for k in ("id","text1","text2")} for r in data]
index = json.loads((base/"candidate_index.json").read_text("utf-8"))
if [r["id"] for r in pairs] != [r["id"] for r in index]:
    raise ValueError("Candidate order changed")
source = (base/"reviewer.html.template").read_text("utf-8")
payload = json.dumps(pairs,ensure_ascii=False).replace("<",r"\u003c")
args.output.mkdir(parents=True, exist_ok=False)
for slot in ("A","B"):
    page = source.replace("__SLOT__",slot).replace("__PAIR_JSON__",payload)
    (args.output/f"reviewer_{slot}.html").write_text(page,encoding="utf-8")
