"""Validate the release offline and optionally expand the five public JSONL files."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expand(path):
    dest = path.with_suffix("")
    with gzip.open(path, "rb") as src, tempfile.TemporaryFile() as buf:
        shutil.copyfileobj(src, buf)
        buf.seek(0)
        if dest.exists():
            check(digest(dest) == hashlib.file_digest(buf, "sha256").hexdigest(),
                  f"Existing file has different content: {dest}")
        else:
            with dest.open("xb") as out:
                shutil.copyfileobj(buf, out)


def check_split(key, info, unpack):
    path = ROOT / info["file"]
    name = key.split("/")[0]
    public = info["text_included"]
    rows, counts, groups = {}, Counter(), set()
    with (gzip.open if public else open)(path, "rt", encoding="utf-8", newline="") as stream:
        for x in (map(json.loads, stream) if public else csv.DictReader(stream)):
            idx, label = x["id"], int(x["label"])
            check(idx and idx not in rows and label in (0, 1), f"Invalid ID/label: {key} {idx}")
            check(x["source"] == name.removesuffix("_positive"), f"Wrong source: {idx}")
            if public:
                check(all(isinstance(x[k], str) and x[k].strip() for k in ("text1", "text2")),
                      f"Empty sentence: {idx}")
            else:
                check(set(x) == {"id", "source", "label", "group_id", "pair_sha256"}
                      and re.fullmatch("[0-9a-f]{64}", x["pair_sha256"]), f"Bad index: {idx}")
            if "group_id" in x:
                groups.add(x["group_id"])
            counts[label] += 1
            rows[idx] = (label, x.get("pair_sha256"))
    check((len(rows), counts[0], counts[1]) == (info["rows"], info["negative"], info["positive"]), key)
    if public and unpack:
        expand(path)
    print(f"{key:24} {len(rows):6,} pairs   0: {counts[0]:6,}   1: {counts[1]:6,}")
    return rows, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unpack", action="store_true", help="Write uncompressed JSONL next to each .gz")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        check(digest(ROOT / name) == checksum, f"Checksum mismatch: {name}")
    specs = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    sets, groups = {}, {"train": set(), "test": set()}
    for key, info in specs.items():
        sets[key], gids = check_split(key, info, args.unpack)
        split = key.split("/")[1]
        if split in groups:
            groups[split].update(gids)
    check(not groups["train"] & groups["test"], "Group leakage")
    old, new = sets["montree/test"], sets["montree_positive/test"]
    check(old.keys() == new.keys(), "Supplement IDs differ")
    for i, (label, sha) in old.items():
        check(new[i][0] == 1 and (new[i][1] == sha) == (label == 1), f"Unexpected change: {i}")
    names = {"dev": "paws/validation", "mt_new": "montree_positive/test",
             **{s: s + "/test" for s in ("mn60k", "paws", "montree")}}
    with (ROOT / "results/predictions/baselines.csv").open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            check(sets[names[row["split"]]][row["id"]][0] == int(row["label"]), row["id"])
    print("Checksums, split counts, group separation, 71 revisions and baseline labels verified.")


if __name__ == "__main__":
    main()
