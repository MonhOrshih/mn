"""Recompute Dice and TF-IDF from the grouped training, Dev and test texts.

This CPU script checks every pair against the released baseline predictions.
It requires all eight JSONL files. For the text-free check, run verify.py.
The optional --output writes new predictions to a previously unused path.
"""
import argparse
import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from verify import (METHODS, ROOT, TEST, read_jsonl, reference, require,
                    source_files, threshold)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def dice(left, right):
    a, b = (re.findall(r"\w+", text) for text in (left, right))
    shared = sum((Counter(a) & Counter(b)).values())
    return 2 * shared / (len(a) + len(b)) if a or b else 1.0


def fit(train, **options):
    """Stream exact document counts. Each training sentence is one document."""
    analyze = TfidfVectorizer(lowercase=False, **options).build_analyzer()
    freq = Counter()
    documents = 0
    for path in train:
        for pair in read_jsonl(path):
            for key in ("text1", "text2"):
                freq.update(set(analyze(normalize(pair[key]))))
                documents += 1
    require(documents == 278052, "Expected 139,026 training pairs")
    vocab = sorted(freq)
    df = np.fromiter((freq[t] for t in vocab), np.float64, count=len(vocab))
    vectorizer = TfidfVectorizer(norm="l2", lowercase=False, vocabulary=vocab, **options)
    vectorizer.idf_ = np.log((1 + documents) / (1 + df)) + 1
    return vectorizer


def cosine(vectorizer, left, right):
    """Raw term counts, smoothed IDF and L2-normalized row-wise dot products."""
    for start in range(0, len(left), 512):
        a = vectorizer.transform(left[start:start + 512])
        b = vectorizer.transform(right[start:start + 512])
        scores = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        yield from np.clip(np.round(scores, 12), 0.0, 1.0).tolist()


def reproduce(root):
    train = [root / "data" / name / "train.jsonl" for name in TEST]
    files = source_files(root)
    for path in [*train, *files.values()]:
        if not path.is_file():
            raise FileNotFoundError(f"Need {path} for refitting. Use verify.py for archived scores.")
    _, original = reference(root)
    rows, left, right = [], [], []
    for split, path in files.items():
        for pair in read_jsonl(path):
            rows.append(dict(split=split, id=pair["id"], label=pair["label"]))
            left.append(normalize(pair["text1"]))
            right.append(normalize(pair["text2"]))

    for row, a, b in zip(rows, left, right):
        row["word_dice_score"] = dice(a, b)
    for method, options in (
        ("word_tfidf", dict(analyzer="word", token_pattern=r"(?u)\b\w+\b")),
        ("char_tfidf", dict(analyzer="char", ngram_range=(3, 5))),
    ):
        print(f"Fitting {method} on training data", flush=True)
        vectorizer = fit(train, **options)
        for row, score in zip(rows, cosine(vectorizer, left, right), strict=True):
            row[method + "_score"] = score
        del vectorizer

    dev = [r for r in rows if r["split"] == "dev"]
    for method in METHODS:
        hits, cut = threshold(dev, method)
        for row in rows:
            score = row[method + "_score"]
            row[method] = int(score >= cut)
            key = row["split"], row["id"]
            ref = original[key]
            require(abs(float(ref[method + "_score"]) - score) <= 1.1e-12 and
                    int(ref[method]) == row[method], f"{method} disagrees at {key}")
        print(f"{method}  threshold {cut}  Dev {hits}/{len(dev)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = reproduce(args.root)
    print(f"All three methods matched on {len(rows)} rows, including Dev and supplement.")
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
