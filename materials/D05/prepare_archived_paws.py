"""Verify Mongolian PAWS rows against the original benchmark and build separate splits."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import argparse

import pyarrow.parquet as pq


cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('private_inputs',type=Path,help='Folder with three original JSONL and two official PAWS Parquet files')
cli.add_argument('output',type=Path,help='New directory for private results')
args=cli.parse_args()
OUT=args.output
OUT.mkdir(parents=True,exist_ok=False)
input_digests=json.loads(Path(__file__).with_name('paws_archive_manifest.json').read_text(encoding='utf-8'))['inputs']
SOURCES={k:{'path':str(args.private_inputs/k),'sha256':v} for k,v in input_digests.items()}
DESKTOP=args.private_inputs/'paraphrase_test.jsonl'
COMMIT = "161ece9501cf0a11f3e48bd356eaa82de46d6a09"
CHECKSUMS = {
    "train": "8dc9ad3e5f30ad9a86b290fe236d528ef23a5751fec9a35d99cbacf68ba277cf",
    "test": "ae342ff12bb84b84b95f468abf5db6cb7c7bd578271299fe9c99be75b8132f4d",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_hash(a, b):
    serial = json.dumps(sorted([norm(a), norm(b)]), ensure_ascii=False)
    return hashlib.sha256(serial.encode()).hexdigest()


def word_key(a, b):
    return tuple(sorted(" ".join(re.findall(r"\w+", norm(t))) for t in (a, b)))


def canonical(split):
    cache=args.private_inputs/f"{split}-00000-of-00001.parquet"
    assert sha(cache) == CHECKSUMS[split]
    return pq.read_table(cache).to_pylist()


def validated_rows(path, expected_sha, split, official):
    assert sha(path) == expected_sha, path
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if (row["source"], row["original_split"]) != ("paws", split):
                continue
            i = row["source_id"]
            original = official[i]
            assert i not in rows and original["label"] == row["label"] in (0, 1)
            assert row["en_key"] == "en:" + pair_hash(original["sentence1"], original["sentence2"])
            assert row["mn_key"] == "mn:" + pair_hash(row["text1"], row["text2"])
            assert all(row[k].strip() for k in ("text1", "text2"))
            rows[i] = {
                "id": f"paws:{split}:{original['id']}",
                "source": "paws", "original_split": split, "source_id": i,
                "official_id": original["id"], "source_group": row["en_key"],
                "text1": row["text1"], "text2": row["text2"],
                "label": row["label"], "source_label": original["label"],
                "translation_file": path.name,
            }
    return rows


def write_jsonl(name, rows):
    path = OUT / f"{name}.jsonl"
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temp, path)
    return {"rows": len(rows), "labels": dict(Counter(r["label"] for r in rows)), "sha256": sha(path)}


def main():
    train_file = SOURCES["combined_train.jsonl"]
    test_file = SOURCES["combined_test.jsonl"]
    original_train, original_test = canonical("train"), canonical("test")
    candidates = validated_rows(Path(train_file["path"]), train_file["sha256"], "train", original_train)
    archived = validated_rows(Path(test_file["path"]), test_file["sha256"], "test", original_test)
    desktop_hash = "7b2963bc0655a081d67f26e20650a62ad00a668583fe5da9207bf5371b0f465d"
    desktop = validated_rows(DESKTOP, desktop_hash, "test", original_test)
    test_by_id = {**desktop, **archived}
    test = [test_by_id[i] for i in sorted(test_by_id)]
    en_test_keys = {word_key(r["sentence1"], r["sentence2"]) for r in original_test}
    mn_test_keys = {word_key(r["text1"], r["text2"]) for r in [*archived.values(), *desktop.values()]}
    train, rejected = [], Counter()
    for i, row in sorted(candidates.items()):
        en = original_train[i]
        if word_key(en["sentence1"], en["sentence2"]) in en_test_keys:
            rejected["official_English_pair_in_test"] += 1
        elif word_key(row["text1"], row["text2"]) in mn_test_keys:
            rejected["translated_Mongolian_pair_in_test"] += 1
        else:
            train.append(row)

    endpoint_train = {norm(r[k]) for r in train for k in ("text1", "text2")}
    endpoint_counts = Counter(sum(norm(r[k]) in endpoint_train for k in ("text1", "text2")) for r in test)
    mn_test_labels = defaultdict(set)
    for r in test:
        mn_test_labels[pair_hash(r["text1"], r["text2"])].add(r["label"])
    assert len({r["id"] for r in test}) == len(test)
    assert set(word_key(r["text1"], r["text2"]) for r in train).isdisjoint(mn_test_keys)
    results = {split: write_jsonl(split, rows) for split, rows in (("train", train), ("test", test))}
    manifest = {
        "dataset": "PAWS-Wiki Labeled (Final), locally machine-translated to Mongolian",
        "language": "mn", "labels": {"0": "non-paraphrase", "1": "paraphrase"},
        "official_reference": {"repository": "google-research-datasets/paws", "revision": COMMIT,
                               "configuration": "labeled_final", "sha256": CHECKSUMS,
                               "sizes": {"train": len(original_train), "test": len(original_test)}},
        "inputs": input_digests,
        "verification": "All local source row indices, original split, English unordered pair hashes, translated pair hashes and labels verified against Google PAWS or the original local translation keys.",
        "train_selection": "Existing 239,943-row project training cohort, restricted to PAWS with original_split=train. Remove training pairs matching English text anywhere in the full official test or Mongolian text in either available version of the official test, with casefolded NFKC unordered word comparisons.",
        "train_candidates": len(candidates), "train_excluded": dict(rejected),
        "test_selection": "One row per true official test ID available in the cleaned Mongolian exports. Prefer project archive wording for shared IDs. Do not synthesize missing translations.",
        "archived_test_ids": len(archived), "desktop_test_ids": len(desktop),
        "archived_only_ids": len(archived.keys() - desktop.keys()), "desktop_only_ids": len(desktop.keys() - archived.keys()),
        "missing_official_test_ids": len(original_test) - len(test), "splits": results,
        "leakage": {"normalized_unordered_pair_overlap": 0, "test_rows_by_number_of_endpoints_seen_in_training": dict(endpoint_counts)},
        "test_translation_audit": {
            "distinct_normalized_unordered_Mongolian_pairs": len(mn_test_labels),
            "normalized_unordered_Mongolian_pairs_with_conflicting_labels": sum(len(s) > 1 for s in mn_test_labels.values()),
        },
        "limitation": "Mongolian machine translations have not been independently human-validated.",
    }
    temp = OUT / "manifest.json.tmp"
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, OUT / "manifest.json")
    print(json.dumps({"splits": results, "train_excluded": dict(rejected), "translation_audit": manifest["test_translation_audit"]}))


if __name__ == "__main__":
    main()
