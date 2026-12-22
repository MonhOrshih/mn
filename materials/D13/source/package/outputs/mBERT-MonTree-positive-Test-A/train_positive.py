"""Fine-tune a fresh binary mBERT classifier on the 6,751 accepted MonTree pairs."""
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
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1] / "work"
HELPERS = OUT.parent / "PAWS-SNLI-MonTree"
sys.path.insert(0, str(HELPERS))
import train_joint as joint

SOURCE = WORK / "joint-models/mbert"
STATE = WORK / "mbert-positive-training"
ROWS = 6751
TRAIN_SHA = "6e089029c3ff5e67b28889c02adee285ca1afd4d1abf21cc54e748f893b2cfd4"
CAPACITY = 2048


def native_model():
    if joint.sha(SOURCE / "model.safetensors") != joint.WEIGHTS["mbert"]:
        raise ValueError("Unexpected pretrained mBERT snapshot")
    tok = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True, use_fast=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        SOURCE, local_files_only=True, num_labels=2, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True)
    if set(info.get("missing_keys", ())) != {"classifier.weight","classifier.bias"} or model.config.model_type != "bert":
        raise ValueError("Expected a pretrained BERT encoder and a newly initialized binary head")
    joint.extend(model, tok, CAPACITY)
    model.config.id2label = {0:"DIFFERENT",1:"SAME"}
    model.config.label2id = {v:k for k,v in model.config.id2label.items()}
    return model, tok


def update(model, tok, cache, indices, divisor, optimizer):
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((),device="cuda")
    for micro in joint.microbatches(indices,cache.lengths,divisor):
        x,y = cache.batch(micro,tok.pad_token_id,CAPACITY)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = model(**x).logits.float()
            # Sum first. Equal weighting per row holds with differently sized
            # microbatches and the partial final optimizer update.
            part = torch.nn.functional.cross_entropy(logits,y,reduction="sum") / len(indices)
        part.backward()
        total_loss += part.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    return total_loss,norm


def resume(path, signature, model, optimizer):
    saved = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    step,divisor = int(saved["step"]),int(saved["divisor"])
    if saved["signature"]!=signature or set(saved["weights"])!=set(params) or not 0<=step<=signature["optimization_steps"]:
        raise ValueError("Checkpoint identity, cursor or parameters differ from this experiment")
    with torch.no_grad():
        for key,p in params.items():
            p.copy_(saved["weights"][key])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return step,divisor


def export(model,tok):
    final = OUT/"final"
    model.to("cpu").eval()
    model.save_pretrained(final,save_original_format=False)
    tok.save_pretrained(final)
    with safe_open(str(final/"model.safetensors"),framework="pt") as sf:
        state = model.state_dict()
        if set(state)!=set(sf.keys()):
            raise ValueError("Native export state inventory mismatch")
        for key,tensor in state.items():
            saved = sf.get_tensor(key)
            if not torch.equal(tensor,saved) or not torch.isfinite(saved).all():
                raise ValueError(f"Nonfinite or differing native tensor {key}")
    manifest = {p.name:{"bytes":p.stat().st_size,"sha256":joint.sha(p)} for p in final.iterdir() if p.is_file()}
    joint.write(OUT/"final_manifest.json",manifest)


def train():
    from data import Cache
    cache = Cache("train")
    if (cache.receipt["input_sha256"]!=TRAIN_SHA or cache.receipt["rows"]!=ROWS or len(cache.labels)!=ROWS
            or not np.all(cache.labels==1) or int(cache.lengths.max())>CAPACITY):
        raise ValueError("Expected all 6,751 accepted, full-length, positive training pairs")
    if joint.sha(SOURCE/"model.safetensors")!=joint.WEIGHTS["mbert"]:
        raise ValueError("Pretrained checkpoint is not the fresh pinned mBERT base")
    order = np.random.default_rng(joint.SEED).permutation(ROWS)
    assert np.array_equal(np.sort(order),np.arange(ROWS))
    batch = joint.EFFECTIVE_BATCH
    total = math.ceil(ROWS/batch)
    signature = {"model":"mbert","base_sha256":joint.WEIGHTS["mbert"],"train_data_sha256":TRAIN_SHA,
                 "train_rows":ROWS,"labels_0_1":[0,ROWS],"epochs":1,"capacity":CAPACITY,
                 "effective_batch":batch,"learning_rate":joint.LR,"seed":joint.SEED,"optimization_steps":total,
                 "data_manifest_sha256":joint.sha(OUT/"data_manifest.json"),"implementation_sha256":joint.sha(Path(__file__)),
                 "training_helpers_sha256":joint.sha(HELPERS/"train_joint.py"),"data_reader_sha256":joint.sha(OUT/"data.py"),
                 "permutation_sha256":hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()}
    if joint.complete_intact(OUT,signature):
        print("Verified completed positive-only mBERT.",flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    STATE.mkdir(parents=True,exist_ok=True)
    set_seed(joint.SEED)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.92)
    torch.set_float32_matmul_precision("highest")
    model,tok = native_model()
    model.to("cuda")
    check = joint.capacity_check(model,tok,CAPACITY)
    model.train()
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    decay = [p for k,p in params.items() if not k.endswith("bias") and "layernorm" not in k.lower()]
    no_decay = [p for k,p in params.items() if k.endswith("bias") or "layernorm" in k.lower()]
    optimizer = torch.optim.AdamW([{"params":decay,"weight_decay":.01},{"params":no_decay,"weight_decay":0.}],
                                  lr=joint.LR,fused=True)
    joint.write(OUT/"training_config.json",{"signature":signature,"capacity_check":check,"max_training_pair_tokens":int(cache.lengths.max()),
               "base_folder":str(SOURCE),"optimizer":"fused AdamW","loss":"plain two-class cross entropy averaged over rows",
               "class_weights":None,"negative_train_rows":0,"frozen_word_embeddings":True,"precision":"BF16 autocast, FP32 weights",
               "schedule":"6% linear warmup, cosine decay","decision":"raw argmax","used_test_examples_for_training":False})
    cp = STATE/"resume.pt"
    start,divisor = resume(cp,signature,model,optimizer) if cp.exists() else (0,1)
    gc.collect()
    warmup = max(1,round(total*.06))
    began = time.perf_counter()
    for offset in range(start,total):
        step = offset+1
        indices = order[offset*batch:step*batch]
        factor = step/warmup if step<=warmup else .5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))
        for group in optimizer.param_groups:
            group["lr"]=joint.LR*factor
        rng_before = torch.cuda.get_rng_state()
        while True:
            try:
                loss,grad = update(model,tok,cache,indices,divisor,optimizer)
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
        if step==1 or step%5==0 or step==total:
            status = {"state":"training","step":step,"steps":total,"seen":seen,"total_rows":ROWS,
                      "loss":float(loss),"grad_norm":float(grad),"eta_seconds":(time.perf_counter()-began)/(step-start)*(total-step)}
            joint.write(OUT/"progress.json",status)
            print(status,flush=True)
        if step==1 or step%32==0 or step==total:
            joint.checkpoint(cp,model,optimizer,signature,step,divisor)
    optimizer.zero_grad(set_to_none=True)
    del optimizer,params,decay,no_decay
    export(model,tok)
    joint.write(OUT/"training_complete.json",{"success":True,"signature":signature,"steps_completed":total,
               "rows_seen_once":ROWS,"labels_0_1":[0,ROWS],"capacity_check":check,"resumed_at_step":start,
               "all_exported_weights_verified":True})
    joint.write(OUT/"progress.json",{"state":"complete","step":total,"steps":total,"seen":ROWS,"total_rows":ROWS})
    print("TRAINING COMPLETE",ROWS,flush=True)


if __name__ == "__main__":
    with FileLock(str(WORK/"local-training.lock"),timeout=120):
        train()
