"""Multiple full passes with the same native models, batches and per-epoch LR cycle as the archived recipe."""
import gc
import os
import hashlib
import math
import time
from pathlib import Path

import train as archived
import numpy as np
import torch
from transformers import set_seed

from train import CLASSES, grad_hash, helpers, inputs, verify_final, write


class EpochPlan:
    """Address batches by completed optimizer updates, including the partial batch in each epoch."""
    def __init__(self, rows, batch_size, epochs, seed):
        if min(rows, batch_size, epochs) < 1:
            raise ValueError("A training plan needs positive rows, batch size and epochs")
        self.rows = rows
        self.batch_size = batch_size
        self.steps_per_epoch = math.ceil(rows / batch_size)
        rng = np.random.default_rng(seed)
        self.orders = [rng.permutation(rows) for _ in range(epochs)]
        expected = np.arange(rows)
        if any(not np.array_equal(np.sort(order), expected) for order in self.orders):
            raise ValueError("An epoch permutation does not visit every row exactly once")
        self.hashes = [hashlib.sha256(order.astype("<i8").tobytes()).hexdigest() for order in self.orders]

    def batch_at(self, completed):
        epoch, offset = divmod(completed, self.steps_per_epoch)
        start = offset * self.batch_size
        return epoch + 1, offset + 1, self.orders[epoch][start:start + self.batch_size]

    def rows_seen(self, completed):
        full_epochs, local_steps = divmod(completed, self.steps_per_epoch)
        return full_epochs * self.rows + local_steps * self.batch_size


def learning_rate_ratio(local_step, warmup_steps, steps_per_epoch):
    if local_step <= warmup_steps:
        return local_step / warmup_steps
    progress = (local_step - warmup_steps) / (steps_per_epoch - warmup_steps)
    return .01 + .99 * .5 * (1. + math.cos(math.pi * progress))


def resume_gemma(path, signature, plan, native, parameters, optimizer):
    # Gemma's historical native loader checks a single-epoch row cursor.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    step = int(state["step"])
    if (state["signature"] != signature or set(parameters) != set(state["parameters"])
            or not 0 <= step <= signature["optimization_steps"] or state["cursor"] != plan.rows_seen(step)):
        raise ValueError("Gemma checkpoint identity, parameters or epoch cursor differ")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(state["parameters"][name])
    optimizer.load_state_dict(state["optimizer"])
    native.restore_rng(state["rng"])
    return step, int(state["microbatch_divisor"])


def train(kind, dataset, epochs, checkpoint_dir):
    gemma = kind == "gemma2"
    capacity = 2048 if gemma else 2000
    out = archived.MODELS / kind / dataset
    out.mkdir(parents=True, exist_ok=True)
    cache = archived.prepare(dataset, kind, capacity)
    native = helpers(kind)
    code = [Path(__file__), Path(archived.__file__), Path(inputs.__file__), Path(native.__file__)]
    if gemma:
        base_sha = native.BASE_SHA
        seed, batch, rate = native.SEED, native.EFFECTIVE_BATCH, native.RATE
    else:
        import train_positive
        import train_mixed
        native.CAPACITY = train_positive.CAPACITY = train_mixed.CAPACITY = capacity
        base_sha = native.joint.WEIGHTS[kind]
        seed, batch, rate = int(os.environ["RUN_SEED"]), native.joint.EFFECTIVE_BATCH, native.joint.LR
        code.extend([Path(native.joint.__file__), Path(train_positive.__file__), Path(train_mixed.__file__)])
    if inputs.sha(inputs.BASE[kind] / "model.safetensors") != base_sha or seed not in (42,43,44) or (batch, rate) != (64, .00002):
        raise ValueError("Unexpected initialization or optimizer settings")
    n = len(cache.labels)
    plan = EpochPlan(n, batch, epochs, seed)
    steps = plan.steps_per_epoch * epochs
    warm = max(1, round(.06 * plan.steps_per_epoch))
    counts = np.bincount(cache.labels, minlength=2)
    weights_cpu = np.zeros(2, dtype=np.float64)
    present = counts != 0
    weights_cpu[present] = n / (present.sum() * counts[present])
    signature = dict(model=kind, dataset=dataset, classes=CLASSES, train_rows=n, labels_0_1=counts.tolist(),
                     source_counts=archived.SPECS[dataset][1], train_data_sha256=archived.SPECS[dataset][3],
                     base_sha256=base_sha, tokenizer_sha256=cache.receipt["tokenizer_sha256"],
                     train_token_receipt_sha256=inputs.sha(cache.folder / "receipt.json"),
                     epoch_permutation_sha256=plan.hashes, steps_per_epoch=plan.steps_per_epoch,
                     capacity=capacity, seed=seed, epochs=epochs, effective_batch=batch, optimization_steps=steps,
                     learning_rate=rate, loss="class-weighted CE on present classes",
                     schedule=dict(type="linear warmup, cosine to positive floor, zero after final update",
                                   minimum_applied_rate_ratio=.01, warmup_steps=warm,
                                   cycle_steps=plan.steps_per_epoch, repeated_each_epoch=True),
                     training_code={p.name + "@" + p.parent.name: inputs.sha(p) for p in code})
    if gemma:
        signature.update(base_revision=native.REVISION, capacity_per_sentence=capacity, prompt=native.PROMPT)
    if (out / "training_complete.json").exists():
        done = inputs.read(out / "training_complete.json")
        if (done["signature"] != signature or not done["success"] or not done["all_exported_weights_verified"]
                or done["steps_completed"] != steps or done["rows_seen"] != n * epochs
                or done["rows_seen_per_epoch"] != [n] * epochs):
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
    cp = checkpoint_dir / kind / dataset / "resume.pt"
    cp.parent.mkdir(parents=True, exist_ok=True)
    start, divisor = 0, 1
    if cp.exists():
        start, divisor = (resume_gemma(cp, signature, plan, native, params, optimizer) if gemma
                          else native.resume(cp, signature, model, optimizer))
        if not 0 <= start <= steps or divisor not in (1, 2, 4, 8, 16, 32):
            raise ValueError("Invalid optimizer resume cursor or microbatch divisor")
    began = time.monotonic()
    for offset in range(start, steps):
        step = offset + 1
        epoch, local, ids = plan.batch_at(offset)
        denom = float(weights_cpu[cache.labels[ids]].sum())
        ratio = learning_rate_ratio(local, warm, plan.steps_per_epoch)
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
        seen = plan.rows_seen(step)
        if local == 1 or local % 20 == 0 or local == plan.steps_per_epoch:
            progress = dict(state="training", epoch=epoch, step=step, steps=steps, seen=seen, total_rows=n*epochs,
                            loss=float(loss), grad_norm=float(norm), learning_rate=rate*ratio,
                            microbatch_divisor=divisor, eta_seconds=(time.monotonic()-began)/(step-start)*(steps-step))
            write(out / "progress.json", progress)
            print(progress, flush=True)
        if local == 1 or local % 128 == 0 or local == plan.steps_per_epoch:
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
          rows_seen=n*epochs, rows_seen_per_epoch=[n]*epochs, resumed_at_step=start,
          last_step=inputs.read(out / "last_step.json"),
          all_exported_weights_verified=True, capacity_check=probe, max_parameter_change=changes,
          execution_seconds_since_resume=time.monotonic()-began))
    write(out / "progress.json", dict(state="complete", epoch=epochs, step=steps, steps=steps, seen=n*epochs, total_rows=n*epochs))
    print("TRAINING COMPLETE", kind, dataset, n, flush=True)
