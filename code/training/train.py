"""Train on the original grouped mixture or run a separate experiment on the public subset."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EPOCHS, BATCH, CAPACITY, RATE = 5, 64, 2000, 2e-5
TRAIN = {"paws": 39943, "montree": 45083, "mn60k": 54000}
TEST = {"paws": 8000, "mn60k": 6000, "montree": 4917}
# Ordered fields common to both the archived JSONL and the portable copy.
HASHES = {
    "train_public": "e2d10b3208fe1c40dbcf766f5c2184e77d718a8bfae6876a01e7c980700d2714",
    "train": "2c34399ee49546a9a2df2d8fad66c089dffe1b105c038e0cb09acac7043f2fdd",
    "paws": "5e3f25a590a0e58e5b0a257898f9a524c7414de01b08b7c7eafd889b0da7dfee",
    "mn60k": "a758e14d5d9e5efe284989f3b145776a14222efc5a61fc15458a9f02298545d2",
    "montree": "5700f920ea8bca6a5b56b28cb520d73318bc77505bfae84a97cf4fbd4f2d52dd",
}
BASE = {
    "mbert": ("876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc",
              "f4a4d5bf7301717e261fafbe26e1eb967f6ba4cb3ae0ab7a29f4642ec229f386"),
    "xlmr": ("6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
             "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c"),
}


def read_split(folder, split, sizes, public_only=False):
    rows, digest = [], hashlib.sha256()
    for name, expected in sizes.items():
        if public_only and name == "montree":
            continue
        path = folder / name / (split + ".jsonl")
        before = len(rows)
        with path.open(encoding="utf-8-sig") as fp:
            for line in fp:
                row = json.loads(line)
                values = [row[key] for key in ("source", "text1", "text2", "label")]
                if (row["source"] != name or type(row["label"]) is not int
                        or row["label"] not in (0, 1) or not row["id"]):
                    raise ValueError(f"Invalid pair in {path}")
                digest.update(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
                rows.append(row)
        if len(rows) - before != expected:
            raise ValueError(f"{path} must have {expected} rows")
        if split == "test":
            if digest.hexdigest() != HASHES[name]:
                raise ValueError(f"Check the original two-class test split and order in {path}")
            digest = hashlib.sha256()
    train_key = "train_public" if public_only else "train"
    if split == "train" and digest.hexdigest() != HASHES[train_key]:
        raise ValueError("Training texts, labels or row order differ from the selected dataset")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {split}")
    print(split, len(rows), "labels", dict(Counter(r["label"] for r in rows)))
    return rows


def orders(seed, n=sum(TRAIN.values())):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(EPOCHS)]


def rate_at(step, steps):
    """Each epoch restarts with a linear warmup and ends at 1% of peak."""
    warm = round(.06 * steps)
    if step <= warm:
        return RATE * (step / warm)
    progress = (step - warm) / (steps - warm)
    return RATE * (.01 + .99 * .5 * (1. + math.cos(math.pi * progress)))


def microbatches(indices, lengths):
    order = indices[np.argsort(-lengths[indices], kind="stable")]
    i = 0
    while i < len(order):
        n = lengths[order[i]]
        size = next(k for upper, k in [(160, 32), (384, 16), (640, 8), (1024, 4),
                                       (1536, 2), (CAPACITY, 1)] if n <= upper)
        stop = min(i + size, len(order))
        if n > 240:
            while stop > i + 1 and lengths[order[stop - 1]] < n * .55:
                stop -= 1
        yield order[i:stop]
        i = stop


class Pairs:
    def __init__(self, rows, tok, bert):
        self.tokens, self.cuts, self.pad, self.bert = [], [], tok.pad_token_id, bert
        self.labels = np.array([r["label"] for r in rows])
        for pos in range(0, len(rows), 256):
            group = rows[pos:pos + 256]
            enc = tok([r["text1"] for r in group], [r["text2"] for r in group],
                      padding=False, truncation=False, return_attention_mask=False,
                      return_token_type_ids=True, verbose=False)
            for j, ids in enumerate(enc["input_ids"]):
                if len(ids) > CAPACITY or not {0, 1}.issubset(enc.sequence_ids(j)):
                    raise ValueError(f"Incomplete or overlong pair {group[j]['id']}")
                types = enc["token_type_ids"][j]
                self.cuts.append(types.index(1) if bert else len(ids))
                self.tokens.append(np.asarray(ids, dtype=np.int32))
        self.lengths = np.array([len(x) for x in self.tokens])

    def batch(self, indices, width=None, device="cuda"):
        import torch
        lengths = self.lengths[indices]
        training = width is None
        width = width or 8 * math.ceil(int(lengths.max()) / 8)
        ids = np.full((len(indices), width), self.pad, dtype=np.int64)
        types = np.zeros_like(ids)
        for j, i in enumerate(indices):
            ids[j, :lengths[j]] = self.tokens[i]
            types[j, self.cuts[i]:lengths[j]] = 1
        mask = np.arange(width)[None, :] < lengths[:, None]
        inputs = {"input_ids": ids, "attention_mask": mask if training else mask.astype(np.int64)}
        if self.bert or not training:
            inputs["token_type_ids"] = types
        return {k: torch.from_numpy(v).to(device) for k, v in inputs.items()}


def initialize(base, kind):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for name, expected in zip(("model.safetensors", "tokenizer.json"), BASE[kind], strict=True):
        with (base / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Check {kind} snapshot and revision for {name}")
    tok = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True)
    model, report = AutoModelForSequenceClassification.from_pretrained(
        base, local_files_only=True, num_labels=2, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True)
    bert = kind == "mbert"
    head = ["classifier"] if bert else ["classifier.dense", "classifier.out_proj"]
    if set(report["missing_keys"]) != {f"{layer}.{x}" for layer in head for x in ("weight", "bias")}:
        raise ValueError("Unexpected pretrained encoder or classification head")
    emb = model.base_model.embeddings
    old = emb.position_embeddings
    offset = 0 if bert else old.padding_idx + 1
    if old.num_embeddings - offset != 512:
        raise ValueError("Unsupported base position table")
    size = CAPACITY + offset
    new = torch.nn.Embedding(size, old.embedding_dim, padding_idx=old.padding_idx)
    with torch.no_grad():
        new.weight[:offset].copy_(old.weight[:offset])
        new.weight[offset:].copy_(old.weight[offset:][torch.arange(CAPACITY) % 512])
    emb.position_embeddings = new
    emb.register_buffer("position_ids", torch.arange(size).expand(1, -1), persistent=False)
    emb.register_buffer("token_type_ids", torch.zeros((1, size), dtype=torch.long), persistent=False)
    model.config.max_position_embeddings = size
    model.config.use_cache = False
    model.config.id2label = {0: "not_paraphrase", 1: "paraphrase"}
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    tok.model_max_length = CAPACITY
    model.get_input_embeddings().requires_grad_(False)
    return model, tok


def fit(model, data, plan):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    model.train()
    decay, fixed = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (fixed if name.endswith("bias") or "norm" in name.lower() else decay).append(param)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": .01},
                             {"params": fixed, "weight_decay": 0.}], lr=RATE, fused=True)
    weights = len(data.labels) / (2 * np.bincount(data.labels))
    w = torch.tensor(weights, dtype=torch.float32, device="cuda")
    steps = math.ceil(len(data.labels) / BATCH)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for epoch, order in enumerate(plan, start=1):
            for step, pos in enumerate(range(0, len(order), BATCH), start=1):
                indices = order[pos:pos + BATCH]
                denominator = float(weights[data.labels[indices]].sum())
                for group in opt.param_groups:
                    group["lr"] = rate_at(step, steps)
                opt.zero_grad(set_to_none=True)
                for micro in microbatches(indices, data.lengths):
                    x = data.batch(micro)
                    y = torch.as_tensor(data.labels[micro], dtype=torch.long, device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(**x).logits.float()
                        loss = torch.nn.functional.cross_entropy(logits, y, weight=w,
                                                                 reduction="sum") / denominator
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if step == 1 or step % 100 == 0 or step == steps:
                    print(f"epoch {epoch}/{EPOCHS}  step {step}/{steps}", flush=True)
    opt.zero_grad(set_to_none=True)


def predict(model, data, rows, target):
    import torch
    model.eval()
    logits = np.empty((len(rows), 2), dtype=np.float32)

    def bucket(i):
        return min(CAPACITY, math.ceil(data.lengths[i] / 32) * 32)

    order = sorted(range(len(rows)), key=bucket)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for width, group in itertools.groupby(order, key=bucket):
            size = min(16, 4096 // width)
            while indices := list(itertools.islice(group, size)):
                x = data.batch(indices, width)
                logits[indices] = model(**x).logits.float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    with target.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "source", "label", "prediction", "probability_1"])
        for row, (a, b) in zip(rows, logits.tolist(), strict=True):
            e = math.exp(-abs(a - b))
            p = (1 if b >= a else e) / (1 + e)
            writer.writerow([row["id"], row["source"], row["label"], int(b > a), p])
    print("ACC", np.mean(logits.argmax(axis=1) == data.labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BASE, default="mbert")
    parser.add_argument("--seed", choices=(42, 43, 44), type=int, default=42)
    parser.add_argument("--base", type=Path, help="Local pretrained snapshot directory")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, help="Default runs/ or runs_public/ in public mode")
    parser.add_argument("--public-only", action="store_true",
                        help="Use PAWS + MN60k only in a separate, unreported experiment")
    parser.add_argument("--check-data", action="store_true", help="Verify pair hashes and exit")
    args = parser.parse_args()
    if args.public_only:
        print("Public subset (PAWS + MN60k). This is a separate experiment.")
    else:
        print("Full grouped experiment (PAWS + MonTree + MN60k).")
    try:
        train = read_split(args.data, "train", TRAIN, args.public_only)
        test = read_split(args.data, "test", TEST, args.public_only)
    except (OSError, KeyError, ValueError) as exc:
        help_text = "Run python code/data.py --unpack or check --data."
        if not args.public_only:
            help_text += (" Full mode requires authorized original MonTree texts in "
                          "montree/train.jsonl and montree/test.jsonl. The CSV indexes alone "
                          "are insufficient. Use --public-only for PAWS + MN60k.")
        parser.error(f"{exc}\n{help_text}")
    plan = orders(args.seed, len(train))
    if args.check_data:
        print("Ordered texts and labels verified. Updates:", len(plan) * math.ceil(len(train) / BATCH))
        return
    if args.base is None:
        parser.error("Supply --base pointing to the pretrained model folder")
    out = args.out or ROOT / ("runs_public" if args.public_only else "runs")
    dest = out / args.model / f"seed{args.seed}"
    if dest.exists():
        parser.error(f"{dest} already exists. Use another --out directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from transformers import set_seed
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA GPU with BF16 support")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.92)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    model, tok = initialize(args.base, args.model)
    model.to("cuda")
    bert = args.model == "mbert"
    training, testing = Pairs(train, tok, bert), Pairs(test, tok, bert)
    lengths = (int(training.lengths.max()), int(testing.lengths.max()))
    if not args.public_only and lengths != ((644, 217) if bert else (473, 163)):
        raise ValueError(f"Unexpected token lengths {lengths}. Check tokenizer and Transformers version")
    dest.mkdir(parents=True)
    fit(model, training, plan)
    model.config._name_or_path = ""
    model.save_pretrained(dest / "final", save_original_format=False)
    tok.save_pretrained(dest / "final")
    torch.use_deterministic_algorithms(False)
    predict(model, testing, test, dest / "predictions.csv")


if __name__ == "__main__":
    main()
