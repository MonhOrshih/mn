"""Evaluate three model families on the PAWS, MN60k and new MonTree tests."""
import argparse
import os
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
from split_data import ends, endpoint_sets, records

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "montree-2141"))
import evaluate_grid as old_grid
from eval_checkpoints import CONTROLS, controls, read
from run_grid import MODEL_PYTHON, PARTS, WORK, ROOT, sha

OUT = ROOT / "outputs/MonTree-50k"
EPOCH3_OUT = ROOT / "outputs/MonTree-50k-epoch3"
SEED = int(os.environ["RUN_SEED"])
if SEED not in (42,43,44): raise ValueError("Wrong seed")
EPOCH5_OUT = ROOT / "results" / f"seed{SEED}"
SPLIT = HERE / "split"


def output_root(epochs):
    return {1: OUT, 3: EPOCH3_OUT, 5: EPOCH5_OUT}[epochs]


def test_specs(manifest):
    if (manifest["input_sha256"].lower() != "a9122c5dc924613b64337d2d9712db463e91df39f51db138fdccea1d303cfba3"
            or manifest["policy"] not in ("random_rows", "aligned", "joint", "independent")):
        raise ValueError("Unexpected MonTree source file or partition policy")
    test = manifest["splits"]["test"]
    counts = tuple(test["labels"].get(str(i), 0) for i in (0, 1))
    if sum(counts) != test["pairs"] or sum(counts) != (4917 if manifest["policy"] == "aligned" else 5000):
        raise ValueError("Unexpected MonTree test size or class distribution")
    result = dict(old_grid.TESTS, montree=(SPLIT / "test.jsonl", test["sha256"], counts))
    mn = manifest["mn60k"]["splits"]["test"]
    if manifest["policy"] == "joint":
        if mn["pairs"] != 6000:
            raise ValueError("Unexpected MN60k test size")
        result["mn60k"] = (SPLIT / "mn60k/test.jsonl", mn["sha256"], tuple(mn["labels"][str(i)] for i in (0, 1)))
    elif mn["sha256"] != result["mn60k"][1]:
        raise ValueError("Historical MN60k test changed")
    return result


def checkpoint(model, mix, manifest, epochs=1, *, run_dir=None):
    if epochs == 1 and mix in CONTROLS:
        return old_grid.resolve_checkpoint(model, mix)
    root = output_root(epochs)
    run = run_dir if run_dir is not None else root / "models" / model / mix
    done = read(run / "training_complete.json")
    sig = done["signature"]
    source = HERE / "source" / f"{mix}.jsonl"
    source_info = read(source.with_name(f"{mix}_receipt.json"))
    train = manifest["splits"]["train"]
    mn_train = manifest["mn60k"]["splits"]["train"]
    available = {"montree": (train["sha256"], train["pairs"]), "mn60k": (mn_train["sha256"], mn_train["pairs"]),
                 "paws": (PARTS["paws"][2], sum(PARTS["paws"][1]))}
    parts = {name: available[name][0] for name in mix.split("_")}
    n = sum(available[name][1] for name in parts)
    steps_per_epoch = math.ceil(n / 64)
    if epochs > 1:
        if (done["rows_seen"] != n * epochs or done["rows_seen_per_epoch"] != [n] * epochs
                or sig["steps_per_epoch"] != steps_per_epoch):
            raise ValueError(f"Incomplete {epochs}-epoch training passes: {run}")
    elif done["rows_seen_once"] != n:
        raise ValueError(f"Incomplete training pass: {run}")
    roots = old_grid.native
    limit = 2048 if model == "gemma2" else 2000
    if (not done["success"] or not done["all_exported_weights_verified"] or sig != read(run / "training_config.json")["signature"]
            or sig["model"] != model or sig["dataset"] != mix or sig["classes"] != roots.CLASSES
            or sig["base_sha256"] != roots.BASES[model] or sig["tokenizer_sha256"] != roots.TOKENIZER[model]
            or (sig["epochs"], sig["seed"], sig["effective_batch"], sig["capacity"]) != (epochs, SEED, 64, limit)
            or not (n == sig["train_rows"] == source_info["rows"])
            or not (done["steps_completed"] == sig["optimization_steps"] == epochs * steps_per_epoch)
            or source_info["parts"] != parts or source_info["labels_0_1"] != sig["labels_0_1"]
            or not (sig["train_data_sha256"] == source_info["data_sha256"] == sha(source))):
        raise ValueError(f"Training provenance mismatch: {run}")
    final = run / "final"
    inventory = read(run / "final_manifest.json")
    files = {f.relative_to(final).as_posix() for f in final.rglob("*") if f.is_file()}
    if set(inventory) != files or any(sha(final / f) != data["sha256"] for f, data in inventory.items()):
        raise ValueError(f"Checkpoint export failed verification: {final}")
    head = inventory["pair_classifier.safetensors"]["sha256"] if model == "gemma2" else None
    identity = dict(model=model, dataset=mix, origin=root.name, path=str(run), capacity=limit,
                    model_sha256=inventory["model.safetensors"]["sha256"], head_sha256=head,
                    train_rows=n, train_sha256=sig["train_data_sha256"], labels_0_1=sig["labels_0_1"],
                    training_receipt_sha256=sha(run / "training_complete.json"), final_manifest_sha256=sha(run / "final_manifest.json"))
    if epochs > 1:
        identity.update(epochs=epochs, seed=sig["seed"], steps_completed=done["steps_completed"])
    if epochs == 5:
        identity["path"] = (root / "models" / model / mix).relative_to(ROOT).as_posix()
    return run, identity


def score_one(model, mix, epochs=1):
    manifest = read(SPLIT / "manifest.json")
    specs = test_specs(manifest)
    rows = old_grid.load_rows(specs)
    run, identity = checkpoint(model, mix, manifest, epochs)
    test_hashes = {k: spec[1] for k, spec in specs.items()}
    dest = output_root(epochs) / "evaluation" / model / mix
    if dest.is_dir():
        prior = read(dest / "result.json")
        if (prior["checkpoint"] != identity or prior["test_sha256"] != test_hashes
                or prior["split_manifest_sha256"] != sha(SPLIT / "manifest.json")
                or prior["predictions_sha256"] != sha(dest / "predictions.csv.gz") or prior["rows"] != len(rows)):
            raise ValueError(f"Existing evaluation does not match weights or data: {dest}")
        return
    native = old_grid.native
    archived = epochs == 1 and mix in CONTROLS
    train_path = (ROOT / controls()[model, mix]["train_path"] if archived else HERE / "source" / f"{mix}.jsonl")
    trained_sentences, trained_pairs = endpoint_sets(records(train_path))
    moved_groups = (set(manifest["old_train_mn_groups_moved_to_test"])
                    if archived and mix in ("mn60k", "paws_mn60k") else set())
    with FileLock(str(WORK / "local-training.lock")):
        outputs = (native.gemma_outputs(rows, run) if model == "gemma2" else
                   native.encoder_outputs(rows, run, model, identity["capacity"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        path = stage / "predictions.csv.gz"
        counts = []
        with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
            fields = ["id", "source", "source_id", "label", "pair_sha256", *outputs[0], "prediction",
                      "shares_training_sentence", "matches_training_pair", "old_mn60k_training_group"]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row, value in zip(rows, outputs, strict=True):
                a, b = value["logit0"], value["logit1"]
                if not (math.isfinite(a) and math.isfinite(b)):
                    raise ValueError(f"Nonfinite prediction at {row['id']}")
                x, y = ends(row)
                writer.writerow(dict(id=row["id"], source=row["source"], source_id=row.get("source_id", row.get("group_id", row["id"])),
                                     label=row["label"], pair_sha256=native.pair_digest(row), **value, prediction=int(b > a),
                                     shares_training_sentence=int(x in trained_sentences or y in trained_sentences),
                                     matches_training_pair=int(tuple(sorted((x, y))) in trained_pairs),
                                     old_mn60k_training_group=int(row["source"] in ("montree", "mn60k") and row["group_id"] in moved_groups)))
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f))
        for row, pred, output in zip(rows, saved, outputs, strict=True):
            if ((pred["id"], pred["source"], int(pred["label"]), pred["pair_sha256"], int(pred["prediction"]))
                    != (row["id"], row["source"], row["label"], native.pair_digest(row), int(output["logit1"] > output["logit0"]))):
                raise ValueError(f"Saved row mismatch: {row['id']}")
        for test in (*specs, "pooled"):
            part = saved if test == "pooled" else [r for r in saved if r["source"] == test]
            novel = [r for r in part if r["shares_training_sentence"] == "0"]
            novel_correct = sum(r["prediction"] == r["label"] for r in novel)
            group_disjoint = [r for r in part if r["old_mn60k_training_group"] == "0"]
            shared = len(part) - len(group_disjoint)
            group_correct = sum(r["prediction"] == r["label"] for r in group_disjoint)
            counts.append(dict(model=model, train=mix, origin=identity["origin"], **native.common.score(test, part),
                               old_mn60k_training_group_rows=shared,
                               evaluation_note="includes rows from historical MN60k training groups" if shared else "",
                               excluding_old_mn60k_training_groups_correct=group_correct,
                               excluding_old_mn60k_training_groups_rows=len(group_disjoint),
                               excluding_old_mn60k_training_groups_accuracy_pct=100*group_correct/len(group_disjoint) if group_disjoint else None,
                               rows_sharing_training_sentence=len(part)-len(novel),
                               rows_matching_training_pair=sum(int(r["matches_training_pair"]) for r in part),
                               unseen_sentences_rows=len(novel), unseen_sentences_correct=novel_correct,
                               unseen_sentences_accuracy_pct=100*novel_correct/len(novel) if novel else None))
        result = dict(checkpoint=identity, test_sha256=test_hashes, rows=len(rows), scores=counts, truncated_rows=0,
                      split_policy=manifest["policy"], split_manifest_sha256=sha(SPLIT / "manifest.json"),
                      decision="argmax, ties to class zero", predictions_sha256=sha(path))
        (stage / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        stage.rename(dest)
    print(" | ".join(f"{r['test']} {r['correct']}/{r['rows']} ({r['accuracy_pct']:.2f}%)" for r in counts), flush=True)


def update_five_epoch_scores():
    results = EPOCH5_OUT / "evaluation"
    specs = test_specs(read(SPLIT / "manifest.json"))
    sizes = {name: sum(spec[2]) for name, spec in specs.items()}
    sizes["pooled"] = sum(sizes.values())
    with FileLock(str(results / "table.lock")):
        scores = []
        for model in MODEL_PYTHON:
            for mix in old_grid.DATASETS:
                result_path = results / model / mix / "result.json"
                if not result_path.is_file():
                    continue
                result = read(result_path)
                records = result["scores"]
                if (result["checkpoint"]["epochs"] != 5 or result["rows"] != sizes["pooled"]
                        or [(r["model"], r["train"], r["test"], r["rows"]) for r in records] !=
                        [(model, mix, test, n) for test, n in sizes.items()]
                        or result["predictions_sha256"] != sha(result_path.with_name("predictions.csv.gz"))):
                    raise ValueError(f"Incomplete results for {model}/{mix}")
                scores.extend(records)
        old_grid.write_table(results / "scores.csv", scores)
    print(f"Saved {len(scores)}/8 test scores for seed {SEED}.", flush=True)


def main(check_only, epochs=1):
    manifest = read(SPLIT / "manifest.json")
    specs = test_specs(manifest)
    rows = old_grid.load_rows(specs)
    runtimes = (dict.fromkeys(MODEL_PYTHON, Path(sys.executable)) if epochs == 5 and sys.platform != "win32"
                else MODEL_PYTHON)
    for model, python in runtimes.items():
        if not python.is_file():
            raise FileNotFoundError(python)
        if epochs == 1:
            for mix in CONTROLS:
                checkpoint(model, mix, manifest)
    print(f"Verified {len(rows):,} test pairs and the configured evaluation interpreter paths.", flush=True)
    if check_only:
        return
    results = output_root(epochs) / "evaluation"
    results.mkdir(parents=True, exist_ok=True)
    with FileLock(str(results / "queue.lock"), timeout=0):
        scores = []
        for model, python in runtimes.items():
            for mix in old_grid.DATASETS:
                if epochs == 3:
                    from remote5080.local_jobs import wait_for_import
                    wait_for_import(model, mix)
                print(f"Evaluating {model} / {mix}", flush=True)
                subprocess.run([str(python), "-B", "-u", str(Path(__file__).resolve()),
                                "--epochs", str(epochs), "--worker", model, mix], cwd=ROOT, check=True)
                if epochs != 5:
                    scores.extend(read(results / model / mix / "result.json")["scores"])
                    old_grid.write_table(results / "scores.csv", scores)
        print(f"Finished 21 models, 3 test scores and 1 pooled score each: {results / 'scores.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, choices=(1, 3, 5), default=1,
                        help="Choose the corresponding checkpoint and results directory")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Verify test data and runtimes before inference")
    action.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker and not args.check:
        parser.error("Select exactly one paired trial with --worker")
    if args.worker:
        if args.worker[0] not in MODEL_PYTHON or args.worker[1] not in old_grid.DATASETS:
            parser.error("Unknown model or training mixture")
        score_one(*args.worker, epochs=args.epochs)
        if args.epochs == 5:
            update_five_epoch_scores()
    else:
        main(args.check, epochs=args.epochs)
