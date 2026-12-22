"""Prepare a seeded MonTree partition and audit shared sources across the corpora."""
import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
CSV_FILE = Path.home() / "Downloads/MonTree_86105_clean_50000.csv"
MN = WORK / "xlmr-three-corpora/mn60k"
PAWS = {
    "train": WORK / "paws-original-run/source/train.jsonl",
    "test": WORK / "paws-mn-corrected/paws-test.jsonl",
    "validation": WORK / "montree-2141/validation/paws.jsonl",
}
SEED = 42
HEADER = ["Дугаар", "Эх өгүүлбэр", "Сэлгэсэн өгүүлбэр", "Шошго"]
SPLITS = ["train", "test"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f]


def ends(row):
    return key(row["text1"]), key(row["text2"])


def report(path, rows):
    return dict(file=path.name, sha256=sha(path), pairs=len(rows),
                labels=dict(sorted(Counter(str(r["label"]) for r in rows).items())),
                sources=len({r.get("source_id", r["group_id"]) for r in rows}),
                groups=len({r["group_id"] for r in rows}))


class Components:
    def __init__(self):
        self.parents = {}

    def root(self, x):
        self.parents.setdefault(x, x)
        while self.parents[x] != x:
            self.parents[x] = self.parents[self.parents[x]]
            x = self.parents[x]
        return x

    def connect(self, x, y):
        self.parents[self.root(x)] = self.root(y)


def inventory():
    with CSV_FILE.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        original = list(reader)
    if header[:4] != HEADER or len(original) != 50000 or len({r[0] for r in original}) != len(original):
        raise ValueError("Unexpected CSV schema, row count or duplicate row ID.")
    graph = Components()
    mt, endpoints = [], []
    for row in original:
        if len(row) != len(header) or row[3] not in ("0", "1"):
            raise ValueError(f"Invalid MonTree record {row[0]}")
        a, b = key(row[1]), key(row[2])
        if not a or not b:
            raise ValueError(f"Missing sentence in MonTree record {row[0]}")
        endpoints.append((a, b))
        graph.connect(a, b)
        mt.append(dict(id=f"montree-50k:{row[0]}", source="montree", row_id=row[0],
                       source_id=hashlib.sha256(a.encode()).hexdigest(), text1=row[1],
                       text2=row[2], label=int(row[3])))
    mn = {split: records(MN / (split + ".jsonl")) for split in SPLITS}
    original_split = {}
    for split, rows in mn.items():
        group_counts = Counter(r["group_id"] for r in rows)
        if set(group_counts.values()) != {10} or original_split.keys() & group_counts.keys():
            raise ValueError("MN60k source groups must have ten rows and be disjoint across old splits.")
        for row in rows:
            anchor = "mn:" + row["group_id"]
            for s in ends(row):
                graph.connect(s, anchor)
            original_split[row["group_id"]] = split
    mn_roots = defaultdict(list)
    for group in sorted(original_split):
        mn_roots[graph.root("mn:" + group)].append(group)
    # Use the lexicographically first original MN group as a stable component ID.
    canonical = {root: groups[0] for root, groups in mn_roots.items()}
    mn_groups = {groups[0]: groups for groups in mn_roots.values()}
    members = {g: [] for g in mn_groups}
    sides = {}
    for g, groups in mn_groups.items():
        historical = {original_split[x] for x in groups}
        if len(historical) != 1:
            raise ValueError("A connected component bridges the historical MN splits.")
        sides[g] = historical.pop()
    for idx, ((a, _), row) in enumerate(zip(endpoints, mt, strict=True)):
        g = canonical[graph.root(a)]
        row["group_id"] = g
        members[g].append(idx)
    return header, original, mt, endpoints, mn, members, mn_groups, sides


def random_holdout(members, rng):
    names = sorted(g for g, rows in members.items() if rows)
    while True:
        hold = {g for g in names if rng.random() < 0.1}
        if sum(len(members[g]) for g in hold) == 5000:
            return hold


def reachable(candidates, members, mn_groups, budget, rng):
    # All MN groups have ten rows. For each reachable (MN groups, MonTree rows)
    # keep one seeded subset of connected components. Identical size classes
    # need only enough representatives to fit the current budget.
    bins = defaultdict(list)
    for g in sorted(candidates):
        bins[len(mn_groups[g]), len(members[g])].append(g)
    items = []
    for (group_count, _), same_size in sorted(bins.items()):
        items.extend(rng.sample(same_size, min(len(same_size), budget // group_count)))
    rng.shuffle(items)
    dp = {(0, 0): ()}
    for g in items:
        weight, n = len(mn_groups[g]), len(members[g])
        for (old, rows), subset in list(dp.items()):
            if old + weight <= budget:
                dp.setdefault((old+weight, rows+n), subset + (g,))
    return dp


def joint_holdout(members, mn_groups, old, rng):
    deficit = 5000 - sum(len(members[g]) for g in old)
    if not deficit:
        return set(old)
    for budget in [4, 8, 16, 32]:
        added = reachable(members.keys()-old, members, mn_groups, budget, rng)
        removed = reachable(old, members, mn_groups, budget, rng)
        solutions = [(k, n) for k, n in added if (k, n-deficit) in removed]
        if solutions:
            smallest = min(k for k, n in solutions)
            k, n = rng.choice(sorted(p for p in solutions if p[0] == smallest))
            return old.difference(removed[k, n-deficit]).union(added[k, n])
    raise ValueError("Could not exchange whole source groups at the requested quotas.")


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def endpoint_sets(rows):
    pairs = {tuple(sorted(ends(r))) for r in rows}
    return {w for pair in pairs for w in pair}, pairs


def overlap(a, b):
    return dict(shared_sentences=len(a[0] & b[0]), shared_unordered_pairs=len(a[1] & b[1]))


def prepare(policy):
    dest = HERE / "split"
    header, orig, mt, endpoints, mn, members, mn_groups, sides = inventory()
    old = {g for g, name in sides.items() if name == "test"}
    rng = random.Random(SEED)
    hold = set(old)
    if policy == "joint":
        hold = joint_holdout(members, mn_groups, old, rng)
    elif policy == "independent":
        hold = random_holdout(members, rng)
    if policy == "random_rows":
        test_indices = set(rng.sample(range(len(mt)), 5000))
    else:
        test_indices = {idx for g in hold for idx in members[g]}
    held_mn = {gid for g in hold for gid in mn_groups[g]}
    buckets = {k: [] for k in SPLITS}
    for i in range(len(mt)):
        buckets["test" if i in test_indices else "train"].append(i)
    test_expected = 4917 if policy == "aligned" else 5000
    if len(buckets["test"]) != test_expected or len(buckets["train"]) + len(buckets["test"]) != 50000:
        raise ValueError("Wrong split size.")
    mt_parts = {split: [mt[i] for i in ids] for split, ids in buckets.items()}
    data = {split: endpoint_sets(rows) for split, rows in mt_parts.items()}
    internal = overlap(data["train"], data["test"])
    if policy != "random_rows" and any(internal.values()):
        raise ValueError("Training and held-out MonTree sentences intersect.")
    if policy == "random_rows":
        training_ends, training_pairs = data["train"]
        test_ends = [endpoints[i] for i in buckets["test"]]
        internal.update(shared_left_sentences=len({endpoints[i][0] for i in buckets["train"]} & {a for a, _ in test_ends}),
                        test_rows_with_training_endpoint=sum(a in training_ends or b in training_ends for a, b in test_ends),
                        test_rows_with_training_pair=sum(tuple(sorted(p)) in training_pairs for p in test_ends))
    all_mt = endpoint_sets(mt)
    paws_ov = {split: overlap(all_mt, endpoint_sets(records(path))) for split, path in PAWS.items()}
    if any(v for pair in paws_ov.values() for v in pair.values()):
        raise ValueError("Found overlapping PAWS and MonTree sentences.")
    orig_mn_test = {r["group_id"] for r in mn["test"]}
    active_mn = mn
    if policy == "joint":
        active_mn = {name: [] for name in SPLITS}
        for old_split in SPLITS:
            for row in mn[old_split]:
                active_mn["test" if row["group_id"] in held_mn else "train"].append(row)
        if [len(active_mn[k]) for k in SPLITS] != [54000, 6000]:
            raise ValueError("Changed MN60k train/test sizes.")
    cross = {k: overlap(data[k], endpoint_sets(active_mn[SPLITS[1-i]])) for i, k in enumerate(SPLITS)}
    mn_to_group = {gid: group for group, gids in mn_groups.items() for gid in gids}
    for i, split in enumerate(SPLITS):
        opposite = active_mn[SPLITS[1-i]]
        shared = ({r["group_id"] for r in mt_parts[split]}
                  & {mn_to_group[r["group_id"]] for r in opposite})
        cross[split].update(shared_components=len(shared),
                            montree_rows_in_shared_components=sum(r["group_id"] in shared for r in mt_parts[split]),
                            opposite_mn60k_rows_in_shared_components=sum(mn_to_group[r["group_id"]] in shared for r in opposite))
        if policy == "random_rows":
            mn_ends, mn_pairs = endpoint_sets(opposite)
            mt_ends, mt_pairs = data[split]
            opp_keys = [ends(r) for r in opposite]
            mt_keys = [endpoints[i] for i in buckets[split]]
            cross[split].update(montree_rows_with_shared_endpoint=sum(a in mn_ends or b in mn_ends for a, b in mt_keys),
                                montree_rows_with_shared_pair=sum(tuple(sorted(p)) in mn_pairs for p in mt_keys),
                                opposite_mn60k_rows_with_shared_endpoint=sum(a in mt_ends or b in mt_ends for a, b in opp_keys),
                                opposite_mn60k_rows_with_shared_pair=sum(tuple(sorted(p)) in mt_pairs for p in opp_keys))
    if policy in ("aligned", "joint") and any(v for pair in cross.values() for v in pair.values()):
        raise ValueError("A cross-corpus training/test endpoint leaked.")
    pair_ids = defaultdict(list)
    for i, (a, b) in enumerate(endpoints):
        pair_ids[tuple(sorted((a, b)))].append(orig[i][0])
    manifest = dict(input_file=CSV_FILE.name, input_sha256=sha(CSV_FILE), policy=policy, seed=SEED,
                    selection={"random_rows":"random.Random(42).sample(range(50000), 5000) in original CSV data row order, without replacement; preserve the historical MN60k and PAWS splits. Connected components used for diagnostics only.",
                               "joint":"Start with the historical group-random MN60k split (seed 42); make seed-42 tie-broken exchanges of the fewest MN groups per side that satisfy both exact 10% row quotas",
                               "aligned":"Inherit the historical group-random MN60k split (seed 42) for every connected MonTree component",
                               "independent":"Seed-42 independent Bernoulli(0.1) component draws, conditioned on exactly 5,000 MonTree rows; keep the historical MN60k split"}[policy],
                    rows=len(mt), normalization="Unicode NFKC, casefold, word characters, single spaces",
                    grouping="Connected components over both MonTree endpoints and both MN60k endpoints linked to their original MN60k group_id",
                    historical_montree_test_rows=sum(len(members[g]) for g in old),
                    old_test_mn_groups_moved_to_train=sorted(orig_mn_test-held_mn) if policy=="joint" else [],
                    old_train_mn_groups_moved_to_test=sorted(held_mn-orig_mn_test) if policy=="joint" else [],
                    internal_train_test_overlap=internal, cross_corpus_opposite_split_overlap=cross,
                    paws_overlap_with_all_montree=paws_ov, duplicate_unordered_input_pair_ids=[ids for ids in pair_ids.values() if len(ids)>1],
                    splits={}, mn60k=dict(splits={}, historical_sha256={s: sha(MN/(s+".jsonl")) for s in SPLITS}))
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        stage = Path(td) / "split"
        stage.mkdir()
        for split in SPLITS:
            rows = mt_parts[split]
            path = stage / (split + ".jsonl")
            save_rows(path, rows)
            csv_path = stage / (split + ".csv")
            with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(orig[i] for i in buckets[split])
            manifest["splits"][split] = dict(**report(path, rows), csv_sha256=sha(csv_path))
            path = MN / (split + ".jsonl")
            if policy == "joint":
                path = stage / "mn60k" / (split + ".jsonl")
                path.parent.mkdir(exist_ok=True)
                save_rows(path, active_mn[split])
            manifest["mn60k"]["splits"][split] = report(path, active_mn[split])
        (stage/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        if dest.exists():
            for p in stage.rglob("*"):
                if p.is_file() and (not (dest/p.relative_to(stage)).is_file() or sha(dest/p.relative_to(stage)) != sha(p)):
                    raise ValueError(f"Different data already present in {dest}.")
        else:
            stage.rename(dest)
    print(json.dumps({s:manifest["splits"][s] for s in SPLITS},ensure_ascii=False,indent=2))
    print("MN60k groups moved in each direction:",len(manifest["old_test_mn_groups_moved_to_train"]))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["random_rows","joint","aligned","independent"], required=True)
    prepare(parser.parse_args().policy)

