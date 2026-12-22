"""Fine-tune a native classifier on verified Mongolian PAWS and its training mixtures."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = Path.home() / "Downloads/PAWS_MN_verified.csv"
DATASET = "paws"
SOURCE_DATA = HERE / "source/train.jsonl"
RECEIPT = HERE / "source/receipt.json"
MODELS = ROOT / "outputs/PAWS-verified"
MIXES = ("paws_montree", "paws_mn60k", "paws_montree_mn60k")


def prepare_source():
    SOURCE_DATA.parent.mkdir(parents=True, exist_ok=True)
    staged = SOURCE_DATA.with_suffix(".tmp")
    labels = Counter()
    with SOURCE.open(encoding="utf-8-sig", newline="") as source, staged.open("wb") as out:
        for row in csv.DictReader(source):
            if row["safe_for_training"].strip() != "1":
                continue
            label = int(row["label"])
            record = dict(id=row["id"], source=DATASET, label=label,
                          text1=row["sentence1_mn"], text2=row["sentence2_mn"])
            out.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
            labels[label] += 1
    staged.replace(SOURCE_DATA)
    def digest(path):
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    receipt = dict(source=str(SOURCE), source_sha256=digest(SOURCE), data_sha256=digest(SOURCE_DATA),
                   rows=labels.total(), labels_0_1=[labels[0], labels[1]],
                   columns=["sentence1_mn", "sentence2_mn", "label"])
    RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Prepared {labels.total()} training pairs", flush=True)


def fit(kind, dataset, *, experiment_dir=HERE, models_dir=MODELS, epochs=1, checkpoint_dir=None):
    sys.path.insert(0, str(ROOT / "work/no-paws-grid/training"))
    import train as trainer
    from filelock import FileLock
    from torch.nn.attention import SDPBackend, sdpa_kernel

    input_dir = experiment_dir / "source"
    if epochs < 1 or (epochs > 1 and checkpoint_dir is None):
        raise ValueError("Multi-epoch training requires an explicit checkpoint directory")
    if dataset == DATASET and epochs == 1:
        source, receipt_path = input_dir / "train.jsonl", input_dir / "receipt.json"
    else:
        source = input_dir / (dataset + ".jsonl")
        receipt_path = input_dir / (dataset + "_receipt.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    trainer.HERE = experiment_dir
    trainer.MODELS = models_dir
    counts = receipt.get("source_counts", {DATASET: receipt["rows"]})
    trainer.SPECS = {dataset: (source, counts, receipt["labels_0_1"], receipt["data_sha256"])}
    attention = nullcontext() if kind == "gemma2" else sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])
    with FileLock(str(ROOT / "work/local-training.lock")), attention:
        if epochs == 1:
            trainer.train(kind, dataset)
        else:
            from multi_epoch import train as train_epochs
            train_epochs(kind, dataset, epochs, checkpoint_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=["mbert", "xlmr", "gemma2"])
    parser.add_argument("dataset", nargs="?", choices=[DATASET, *MIXES], default=DATASET)
    parser.add_argument("--mixes", action="store_true")
    args = parser.parse_args()
    if args.mixes:
        from filelock import FileLock
        from mixes import prepare_mixes
        with FileLock(str(HERE / "mix-queue.lock"), timeout=0):
            prepare_mixes()
            # Give the active single-corpus queue time to export both classifiers.
            with FileLock(str(HERE / "queue.lock")):
                pass
            for dataset in MIXES:
                for kind in ("mbert", "xlmr"):
                    subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), kind, dataset],
                                   check=True)
    elif args.model:
        fit(args.model, args.dataset)
    else:
        from filelock import FileLock
        with FileLock(str(HERE / "queue.lock"), timeout=0):
            prepare_source()
            for kind in ("mbert", "xlmr"):
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), kind], check=True)
