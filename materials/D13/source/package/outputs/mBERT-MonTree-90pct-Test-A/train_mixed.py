"""Train fresh mBERT on the 90% complement and every accepted MonTree pair."""
import gc
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from safetensors import safe_open
from transformers import set_seed

OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1] / "work"
PREVIOUS = OUT.parent / "mBERT-MonTree-positive-Test-A"
sys.path.append(str(PREVIOUS))
from train_positive import CAPACITY, SOURCE, joint, native_model, resume

STATE = WORK / "mbert-90pct-training"
N_COMPLEMENT, N_MONTREE = 215949, 6751
ROWS = N_COMPLEMENT + N_MONTREE


def training_signature(cache, order):
    source_counts = dict(zip(("paws", "snli", "montree"), np.bincount(cache.sources, minlength=3).tolist(), strict=True))
    counts = np.bincount(cache.labels, minlength=2)
    if (cache.receipt["rows"] != ROWS or len(order) != ROWS or len(cache.labels) != ROWS
            or len(counts) != 2 or min(counts) <= 0 or source_counts["montree"] != N_MONTREE
            or not np.all(cache.sources[N_COMPLEMENT:] == 2) or not np.all(cache.labels[N_COMPLEMENT:] == 1)
            or int(cache.lengths.max()) > CAPACITY or not np.array_equal(np.sort(order), np.arange(ROWS))):
        raise ValueError("Expected full native inputs for exactly the original complement and all positive MonTree rows")
    manifest = OUT / "data_manifest.json"
    if joint.read(manifest)["files"]["train"]["input_sha256"] != cache.receipt["input_sha256"]:
        raise ValueError("Training cache and published raw training split disagree")
    return {"model":"mbert", "base_sha256":joint.WEIGHTS["mbert"], "capacity":CAPACITY,
            "epochs":1, "train_rows":ROWS, "labels_0_1":counts.tolist(), "source_counts":source_counts,
            "complement_rows":N_COMPLEMENT, "montree_rows":N_MONTREE, "seed":joint.SEED,
            "learning_rate":joint.LR, "effective_batch":joint.EFFECTIVE_BATCH, "optimization_steps":math.ceil(ROWS/joint.EFFECTIVE_BATCH),
            "train_data_sha256":cache.receipt["input_sha256"], "data_manifest_sha256":joint.sha(manifest),
            "implementation_sha256":joint.sha(Path(__file__)), "data_reader_sha256":joint.sha(OUT/"data.py"),
            "native_model_helpers_sha256":joint.sha(PREVIOUS/"train_positive.py"), "joint_helpers_sha256":joint.sha(Path(joint.__file__)),
            "permutation_sha256":hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()}


def update(model, tok, cache, indices, divisor, optimizer, weights, denominator):
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((),device="cuda")
    for micro in joint.microbatches(indices,cache.lengths,divisor):
        x, y = cache.batch(micro,tok.pad_token_id,CAPACITY)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = model(**x).logits.float()
            loss = torch.nn.functional.cross_entropy(logits,y,weight=weights,reduction="sum") / denominator
        loss.backward()
        total_loss += loss.detach()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    return total_loss,grad


def export(model,tok):
    final = OUT/"final"
    model.to("cpu").eval()
    model.save_pretrained(final,save_original_format=False)
    tok.save_pretrained(final)
    with safe_open(str(final/"model.safetensors"),framework="pt") as sf:
        state = model.state_dict()
        if set(state)!=set(sf.keys()):
            raise ValueError("Native export state inventory mismatch")
        for key,expected in state.items():
            actual = sf.get_tensor(key)
            if not torch.equal(actual,expected) or not torch.isfinite(actual).all():
                raise ValueError(f"Nonfinite or changed exported tensor {key}")
    joint.write(OUT/"final_manifest.json",{p.name:{"bytes":p.stat().st_size,"sha256":joint.sha(p)}
                                           for p in final.iterdir() if p.is_file()})


def train():
    from data import Cache
    cache = Cache("train")
    order = np.random.default_rng(joint.SEED).permutation(ROWS)
    sig = training_signature(cache,order)
    if joint.complete_intact(OUT,sig):
        print("Verified completed 90% complement + MonTree mBERT.",flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    STATE.mkdir(parents=True,exist_ok=True)
    set_seed(joint.SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(.92)
    # This helper loads only the pinned pretrained BERT file, creates a fresh
    # binary head, freezes the word table and extends the positional table.
    model,tok = native_model()
    model.to("cuda")
    capacity_check = joint.capacity_check(model,tok,CAPACITY)
    model.train()
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    decay = [p for k,p in params.items() if not k.endswith("bias") and "layernorm" not in k.lower()]
    no_decay = [p for k,p in params.items() if k.endswith("bias") or "layernorm" in k.lower()]
    optimizer = torch.optim.AdamW([{"params":decay,"weight_decay":.01},{"params":no_decay,"weight_decay":0.}],
                                  lr=joint.LR,fused=True)
    class_weights = ROWS/(2*np.asarray(sig["labels_0_1"],dtype=np.float64))
    weights = torch.tensor(class_weights,dtype=torch.float32,device="cuda")
    joint.write(OUT/"training_config.json",{"signature":sig,"capacity_check":capacity_check,
               "base_folder":str(SOURCE),"optimizer":"fused AdamW","frozen_word_embeddings":True,
               "class_weights":class_weights.tolist(),"loss":"Weighted CE sum normalized by total label weights per optimizer update",
               "schedule":"6% linear warmup, cosine decay","precision":"BF16 autocast, FP32 parameters",
               "max_training_pair_tokens":int(cache.lengths.max()),"decision":"raw argmax","used_test_examples_for_training":False})
    cp = STATE/"resume.pt"
    start,divisor = resume(cp,sig,model,optimizer) if cp.exists() else (0,1)
    gc.collect()
    total,batch = sig["optimization_steps"],joint.EFFECTIVE_BATCH
    warmup = max(1,round(total*.06))
    began = time.perf_counter()
    for offset in range(start,total):
        step = offset+1
        indices = order[offset*batch:step*batch]
        denominator = float(class_weights[cache.labels[indices]].sum())
        factor = step/warmup if step<=warmup else .5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))
        for group in optimizer.param_groups:
            group["lr"]=joint.LR*factor
        rng_before = torch.cuda.get_rng_state()
        while True:
            try:
                loss,grad = update(model,tok,cache,indices,divisor,optimizer,weights,denominator)
                break
            except torch.OutOfMemoryError:
                if divisor>=32:
                    raise
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.set_rng_state(rng_before)
            divisor *= 2
            print("Retrying full uncommitted update",step,"microbatch divisor",divisor,flush=True)
        optimizer.step()
        seen = min(step*batch,ROWS)
        if step==1 or step%10==0 or step==total:
            status = {"state":"training","step":step,"steps":total,"seen":seen,"total_rows":ROWS,
                      "loss":float(loss),"grad_norm":float(grad),"eta_seconds":(time.perf_counter()-began)/(step-start)*(total-step)}
            joint.write(OUT/"progress.json",status)
            if step==1 or step%100==0 or step==total:
                print(status,flush=True)
        if step==1 or step%128==0 or step==total:
            joint.checkpoint(cp,model,optimizer,sig,step,divisor)
    optimizer.zero_grad(set_to_none=True)
    del optimizer,params,decay,no_decay
    export(model,tok)
    joint.write(OUT/"training_complete.json",{"success":True,"signature":sig,"steps_completed":total,
               "rows_seen_once":ROWS,"capacity_check":capacity_check,"resumed_at_step":start,"all_exported_weights_verified":True})
    joint.write(OUT/"progress.json",{"state":"complete","step":total,"steps":total,"seen":ROWS,"total_rows":ROWS})
    print("TRAINING COMPLETE",ROWS,flush=True)


if __name__=="__main__":
    with FileLock(str(WORK/"local-training.lock"),timeout=120):
        train()
