"""Train one native model on one of the frozen MonTree/MN60k training sets."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from contextlib import nullcontext

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "3")

import numpy as np
import torch
from filelock import FileLock
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import set_seed

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
MODELS = WORK.parent / "outputs/No-PAWS-grid/models"
sys.path.insert(0, str(WORK / "separate-paws-snli/code"))
import inputs
from train_separate import helpers, verify_final

SPECS = {
    "montree": (WORK / "xlmr-three-corpora/montree/train.jsonl", {"montree": 5851}, [0, 5851],
                "f6fe7ea1cffd3c081b078af4cbbb7ecd216e9f851ffcedbae7749fd5c16295e2"),
    "mn60k": (WORK / "xlmr-three-corpora/mn60k/train.jsonl", {"mn60k": 54000}, [27000, 27000],
              "73822d673df1d9fd9f6d034f61f626221706c181a23da66bd789235998664fe8"),
    "pooled": (WORK / "gemma-two-corpora/pooled/train.jsonl", {"montree": 5851, "mn60k": 54000}, [27000, 32851],
               "6f7a13c1c0a32628e2367b06808c4c823efe05cae64ccdb5e9466b197397ae7f"),
}
CLASSES = ["not_paraphrase", "paraphrase"]


def write(path, value):
    for attempt in range(60):
        try:
            inputs.write(path, value)
            return
        except PermissionError as err:
            if getattr(err, "winerror", None) not in (5, 32) or attempt == 59:
                raise
            time.sleep(.25)


def prepare(train, kind, capacity):
    source, expected, labels, digest = SPECS[train]
    inputs.DATA = HERE / "data"
    inputs.CAPACITY = capacity
    native_file = inputs.DATA / train / "train.jsonl"
    native_file.parent.mkdir(parents=True, exist_ok=True)
    if inputs.sha(source) != digest:
        raise ValueError("Unrecognized or changed frozen training data")
    if not native_file.exists():
        os.link(source, native_file)
    counts = Counter(row["source"] for row in inputs.rows(native_file))
    cache = inputs.Cache(train, kind, "train")
    if (dict(counts) != expected or cache.receipt["input_sha256"] != digest
            or cache.receipt["labels_0_1"] != labels or cache.receipt["truncated_rows"] != 0
            or cache.receipt["capacity"] != capacity or int(cache.max_lengths.max()) > capacity):
        raise ValueError("Training rows, class counts or full-length tokens differ")
    if kind == "mbert" and (not cache.bert or np.any(cache.starts < 2) or np.any(cache.starts >= cache.lengths - 1)):
        raise ValueError("Invalid mBERT native pair segments")
    if kind == "xlmr" and np.any(cache.starts):
        raise ValueError("Unexpected nonzero XLM-R segment IDs")
    return cache


def grad_hash(parameters):
    digest = hashlib.sha256()
    for p in parameters:
        if p.grad is None:
            raise ValueError("A trainable parameter has no gradient")
        digest.update(p.grad.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def train(kind, dataset):
    gemma = kind == "gemma2"
    capacity = 2048 if gemma else 2000
    out = MODELS / kind / dataset
    out.mkdir(parents=True, exist_ok=True)
    cache = prepare(dataset, kind, capacity)
    native = helpers(kind)
    code = [Path(__file__), Path(inputs.__file__), Path(native.__file__)]
    if gemma:
        base_sha = native.BASE_SHA
        seed, batch, rate = native.SEED, native.EFFECTIVE_BATCH, native.RATE
    else:
        import train_positive
        import train_mixed
        native.CAPACITY = train_positive.CAPACITY = train_mixed.CAPACITY = capacity
        base_sha = native.joint.WEIGHTS[kind]
        seed, batch, rate = native.joint.SEED, native.joint.EFFECTIVE_BATCH, native.joint.LR
        code.extend([Path(native.joint.__file__), Path(train_positive.__file__), Path(train_mixed.__file__)])
    if inputs.sha(inputs.BASE[kind] / "model.safetensors") != base_sha or (seed, batch, rate) != (42, 64, .00002):
        raise ValueError("Unexpected initialization or optimizer settings")
    n = len(cache.labels)
    order = np.random.default_rng(seed).permutation(n)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Training order does not visit every row")
    steps = math.ceil(n / batch)
    warm = max(1, round(.06 * steps))
    counts = np.bincount(cache.labels, minlength=2)
    weights_cpu = np.zeros(2, dtype=np.float64)
    present = counts != 0
    weights_cpu[present] = n / (present.sum() * counts[present])
    signature = dict(model=kind, dataset=dataset, classes=CLASSES, train_rows=n, labels_0_1=counts.tolist(),
                     source_counts=SPECS[dataset][1], train_data_sha256=SPECS[dataset][3],
                     base_sha256=base_sha, tokenizer_sha256=cache.receipt["tokenizer_sha256"],
                     train_token_receipt_sha256=inputs.sha(cache.folder / "receipt.json"),
                     permutation_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                     capacity=capacity, seed=seed, epochs=1, effective_batch=batch, optimization_steps=steps,
                     learning_rate=rate, loss="class-weighted CE on present classes",
                     schedule=dict(type="linear warmup, cosine to positive floor, zero after final update",
                                   minimum_applied_rate_ratio=.01, warmup_steps=warm),
                     training_code={p.name + "@" + p.parent.name: inputs.sha(p) for p in code})
    if gemma:
        signature.update(base_revision=native.REVISION, capacity_per_sentence=capacity, prompt=native.PROMPT)
    if (out / "training_complete.json").exists():
        done = inputs.read(out / "training_complete.json")
        if done["signature"] != signature or done["rows_seen_once"] != n or not done["success"]:
            raise ValueError("Existing model is not the requested training run")
        verify_final(out)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native training requires a BF16 capable GPU")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.90 if gemma else .92)
    if not gemma:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    set_seed(seed)
    if gemma:
        model, head = native.open_base()
        head.to("cuda").train()
    else:
        model, tok = train_positive.native_model() if kind == "mbert" else native.fresh_model()
        model.config.id2label = dict(enumerate(CLASSES))
        model.config.label2id = {label: i for i, label in model.config.id2label.items()}
        dim = model.base_model.embeddings.position_embeddings.num_embeddings
        if dim != capacity + (0 if kind == "mbert" else 2) or tok.model_max_length != capacity:
            raise ValueError("Unexpected native positional table or tokenizer capacity")
    model.to("cuda")
    probe = native.check_capacity(model) if gemma else native.joint.capacity_check(model, tok, capacity)
    model.train()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if gemma:
        params = {"encoder." + k: v for k, v in params.items()}
        params.update({"head." + k: v for k, v in head.named_parameters()})
        monitor = ["head.weight", next(k for k, v in params.items() if k.startswith("encoder.") and v.ndim == 2)]
    elif kind == "mbert":
        monitor = ["classifier.weight", "bert.encoder.layer.0.attention.self.query.weight"]
    else:
        monitor = ["classifier.out_proj.weight", "roberta.encoder.layer.0.attention.self.query.weight"]
    initial = {k: params[k].detach().cpu().clone() for k in monitor}
    fixed, decay = [], []
    for name, p in params.items():
        (fixed if name.endswith("bias") or "norm" in name.lower() else decay).append(p)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": .01}, {"params": fixed, "weight_decay": 0.}],
                                  lr=rate, fused=True)
    weights = torch.tensor(weights_cpu, dtype=torch.float32, device="cuda")
    write(out / "training_config.json", dict(signature=signature, capacity_check=probe, truncated_rows=0,
          max_training_tokens=int(cache.max_lengths.max()), class_weights=weights_cpu.tolist(),
          trainable_parameters=sum(p.numel() for p in params.values()), frozen_word_embeddings=True,
          optimizer="AdamW", precision="BF16 autocast with FP32 weights and Adam states"))
    cp = HERE / "checkpoints" / kind / dataset / "resume.pt"
    cp.parent.mkdir(parents=True, exist_ok=True)
    start, divisor = 0, 1
    if cp.exists():
        start, divisor = (native.load_checkpoint(cp, signature, params, optimizer) if gemma
                          else native.resume(cp, signature, model, optimizer))
    began = time.monotonic()
    for offset in range(start, steps):
        step = offset + 1
        ids = order[offset * batch:step * batch]
        denom = float(weights_cpu[cache.labels[ids]].sum())
        ratio = step / warm if step <= warm else .01 + .99 * .5 * (1. + math.cos(math.pi * (step-warm)/(steps-warm)))
        for group in optimizer.param_groups:
            group["lr"] = rate * ratio
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        while True:
            try:
                if gemma:
                    loss, norm = native.update(model, head, cache, ids, cache.max_lengths, weights, denom,
                                               params, optimizer, divisor)
                else:
                    loss, norm = native.update(model, tok, cache, ids, divisor, optimizer, weights, denom)
                    if step <= 2:
                        first = grad_hash(params.values())
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(cuda_rng)
                        loss, norm = native.update(model, tok, cache, ids, divisor, optimizer, weights, denom)
                        if first != grad_hash(params.values()):
                            raise ValueError(f"Gradient replay mismatch at step {step}")
                break
            except torch.OutOfMemoryError:
                if divisor >= 32:
                    raise
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
            divisor *= 2
        if step == steps:
            before = params[monitor[0]].detach().clone()
        optimizer.step()
        if step == steps:
            delta = float((params[monitor[0]].detach() - before).abs().max())
            if not math.isfinite(delta) or delta <= 0:
                raise ValueError("Final partial minibatch did not change the native head")
            write(out / "last_step.json", dict(rows=len(ids), learning_rate=rate*ratio, max_head_change=delta))
            for group in optimizer.param_groups:
                group["lr"] = 0.
        seen = min(n, step * batch)
        if step == 1 or step % 20 == 0 or step == steps:
            progress = dict(state="training", step=step, steps=steps, seen=seen, total_rows=n,
                            loss=float(loss), grad_norm=float(norm), learning_rate=rate*ratio,
                            microbatch_divisor=divisor, eta_seconds=(time.monotonic()-began)/(step-start)*(steps-step))
            write(out / "progress.json", progress)
            print(progress, flush=True)
        if step == 1 or step % 128 == 0 or step == steps:
            if gemma:
                native.checkpoint(cp, signature, params, optimizer, step, seen, divisor)
            else:
                native.joint.checkpoint(cp, model, optimizer, signature, step, divisor)
    changes = {k: float((params[k].detach().cpu() - v).abs().max()) for k, v in initial.items()}
    if not all(math.isfinite(v) and v > 0 for v in changes.values()):
        raise ValueError("Expected native encoder and classifier to update")
    optimizer.zero_grad(set_to_none=True)
    del optimizer, params, decay, fixed
    if gemma:
        native.OUT = out
        native.export(model, head)
    else:
        native.export(out, model, tok, initial)
    verify_final(out)
    write(out / "training_complete.json", dict(success=True, signature=signature, steps_completed=steps,
          rows_seen_once=n, resumed_at_step=start, last_step=inputs.read(out / "last_step.json"),
          all_exported_weights_verified=True, capacity_check=probe, max_parameter_change=changes,
          execution_seconds_since_resume=time.monotonic()-began))
    write(out / "progress.json", dict(state="complete", step=steps, steps=steps, seen=n, total_rows=n))
    print("TRAINING COMPLETE", kind, dataset, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mbert", "xlmr", "gemma2"])
    parser.add_argument("dataset", choices=SPECS)
    args = parser.parse_args()
    context = nullcontext() if args.model == "gemma2" else sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])
    with FileLock(str(WORK / "local-training.lock")), context:
        train(args.model, args.dataset)
