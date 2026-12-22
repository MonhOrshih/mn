"""Train a separate fresh XLM-R pair classifier for each frozen protocol."""
import argparse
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

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
MIXED = ROOT.parent / "mBERT-MonTree-90pct-Test-A"
sys.path.append(str(MIXED))
from train_mixed import joint, resume, update

BASE = WORK / "joint-models/xlmr"
CAPACITY = 2048
PROTOCOLS = {
    "A1": (6751,[0,6751],"6e089029c3ff5e67b28889c02adee285ca1afd4d1abf21cc54e748f893b2cfd4"),
    "A2": (222700,[109631,113069],"fa2b7bf081fcb755e50e4858b19d060fe40e19a6e85dc502f12c7f360e8049d6"),
    "B":  (5851,[0,5851],"2fd0760a8a2b4f49ceba7aef34b44a0fe29c05a6a4455d1e235e8cfffa2561c1"),
}


def fresh_model():
    if joint.sha(BASE/"model.safetensors") != joint.WEIGHTS["xlmr"]:
        raise ValueError("The local pretrained XLM-R snapshot differs from the verified base")
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    model,info = AutoModelForSequenceClassification.from_pretrained(
        BASE,local_files_only=True,num_labels=2,dtype=torch.float32,
        attn_implementation="sdpa",output_loading_info=True)
    new_head = {f"classifier.{layer}.{param}" for layer in ("dense","out_proj") for param in ("weight","bias")}
    if model.config.model_type!="xlm-roberta" or set(info.get("missing_keys",()))!=new_head or info.get("mismatched_keys"):
        raise ValueError("Expected a pretrained XLM-R encoder and precisely four new head tensors")
    joint.extend(model,tok,CAPACITY)
    model.config.id2label = {0:"DIFFERENT",1:"SAME"}
    model.config.label2id = {v:k for k,v in model.config.id2label.items()}
    if model.config.max_position_embeddings!=CAPACITY+2 or tok.num_special_tokens_to_add(pair=True)!=4:
        raise ValueError("XLM-R native pair encoding or usable positional capacity differs")
    return model,tok


def signature(protocol,cache,order):
    n,labels,digest = PROTOCOLS[protocol]
    observed = np.bincount(cache.labels,minlength=2).tolist()
    sources = np.bincount(cache.sources,minlength=3).tolist()
    expected_sources = [36021,179928,6751] if protocol=="A2" else [0,0,n]
    if (cache.receipt["rows"]!=n or cache.receipt["input_sha256"]!=digest or len(cache.labels)!=n
            or observed!=labels or sources!=expected_sources or int(cache.lengths.max())>CAPACITY
            or not np.array_equal(np.sort(order),np.arange(n))):
        raise ValueError(f"Protocol {protocol} training rows, token cache, permutation or labels differ")
    receipt = WORK/"xlmr-gemma2-three-tests"/"xlmr"/protocol/"train/receipt.json"
    return {"model":"xlmr","protocol":protocol,"base_sha256":joint.WEIGHTS["xlmr"],"train_data_sha256":digest,
            "train_cache_receipt_sha256":joint.sha(receipt),"data_reader_sha256":joint.sha(ROOT/"data.py"),
            "implementation_sha256":joint.sha(Path(__file__)),"joint_helpers_sha256":joint.sha(Path(joint.__file__)),
            "mixed_update_sha256":joint.sha(MIXED/"train_mixed.py"),"resume_helpers_sha256":joint.sha(ROOT.parent/"mBERT-MonTree-positive-Test-A/train_positive.py"),
            "capacity":CAPACITY,"train_rows":n,"labels_0_1":labels,"source_counts":dict(zip(("paws","snli","montree"),sources,strict=True)),
            "epochs":1,"effective_batch":joint.EFFECTIVE_BATCH,"optimization_steps":math.ceil(n/joint.EFFECTIVE_BATCH),
            "seed":joint.SEED,"learning_rate":joint.LR,"permutation_sha256":hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()}


def export(out,model,tok,initial):
    final = out/"final"
    model.to("cpu").eval()
    state = model.state_dict()
    deltas = {name:float((state[name]-v).abs().max()) for name,v in initial.items()}
    if any(not math.isfinite(d) or d<=0 for d in deltas.values()):
        raise ValueError("The classifier or first attention layer did not change from initialization")
    model.save_pretrained(final,save_original_format=False)
    tok.save_pretrained(final)
    with safe_open(str(final/"model.safetensors"),framework="pt") as f:
        if set(state)!=set(f.keys()):
            raise ValueError("Native export tensor inventory differs")
        for k,expected in state.items():
            actual = f.get_tensor(k)
            if not torch.equal(expected,actual) or not torch.isfinite(actual).all():
                raise ValueError(f"Nonfinite or differing saved parameter: {k}")
    joint.write(out/"final_manifest.json",{p.name:{"sha256":joint.sha(p),"bytes":p.stat().st_size}
                                         for p in final.iterdir() if p.is_file()})
    return deltas


def train(protocol):
    import data
    if Path(data.__file__).resolve()!=ROOT/"data.py":
        raise RuntimeError("Unexpected dataset implementation")
    cache = data.Cache("xlmr",protocol,"train")
    n = PROTOCOLS[protocol][0]
    order = np.random.default_rng(joint.SEED).permutation(n)
    sig = signature(protocol,cache,order)
    out = ROOT/"xlmr"/protocol
    out.mkdir(parents=True,exist_ok=True)
    if joint.complete_intact(out,sig):
        print("Verified completed XLM-R",protocol,flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    state = WORK/"xlmr-gemma2-three-tests/training/xlmr"/protocol
    state.mkdir(parents=True,exist_ok=True)
    set_seed(joint.SEED)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.92)
    torch.set_float32_matmul_precision("highest")
    model,tok = fresh_model()
    initial = {k:p.detach().clone() for k,p in model.named_parameters()
               if k in {"classifier.out_proj.weight","roberta.encoder.layer.0.attention.self.query.weight"}}
    if len(initial)!=2:
        raise ValueError("Expected to verify two model parameters against initialization")
    model.to("cuda")
    capacity = joint.capacity_check(model,tok,CAPACITY)
    model.train()
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    decay = [p for k,p in params.items() if not k.endswith("bias") and "layernorm" not in k.lower()]
    no_decay = [p for k,p in params.items() if k.endswith("bias") or "layernorm" in k.lower()]
    optimizer = torch.optim.AdamW([{"params":decay,"weight_decay":.01},{"params":no_decay,"weight_decay":0.}],
                                  lr=joint.LR,fused=True)
    class_weights = n/(2*np.asarray(sig["labels_0_1"],dtype=float)) if protocol=="A2" else None
    weights = torch.tensor(class_weights,dtype=torch.float32,device="cuda") if class_weights is not None else None
    joint.write(out/"training_config.json",{"signature":sig,"base_folder":str(BASE),"capacity_check":capacity,
               "max_training_pair_tokens":int(cache.lengths.max()),"loss":"weighted CE" if weights is not None else "plain CE",
               "class_weights":class_weights.tolist() if weights is not None else None,"frozen_word_embeddings":True,
               "precision":"BF16 autocast, FP32 weights","optimizer":"fused AdamW","schedule":"6% linear warmup, cosine decay",
               "decision":"raw argmax","used_test_examples_for_training":False})
    checkpoint = state/"resume.pt"
    start,divisor = resume(checkpoint,sig,model,optimizer) if checkpoint.exists() else (0,1)
    gc.collect()
    total,batch = sig["optimization_steps"],joint.EFFECTIVE_BATCH
    warmup = max(1,round(total*.06))
    began = time.perf_counter()
    for offset in range(start,total):
        step = offset+1
        indices = order[offset*batch:step*batch]
        denominator = float(class_weights[cache.labels[indices]].sum()) if weights is not None else len(indices)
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
            print("Retrying complete update",protocol,step,"microbatch divisor",divisor,flush=True)
        optimizer.step()
        seen = min(step*batch,n)
        if step==1 or step%10==0 or step==total:
            status = {"state":"training","step":step,"steps":total,"seen":seen,"total_rows":n,
                      "loss":float(loss),"grad_norm":float(grad),"eta_seconds":(time.perf_counter()-began)/(step-start)*(total-step)}
            joint.write(out/"progress.json",status)
            if step==1 or step%100==0 or step==total:
                print(status,flush=True)
        interval = 128 if protocol=="A2" else 32
        if step==1 or step%interval==0 or step==total:
            joint.checkpoint(checkpoint,model,optimizer,sig,step,divisor)
    optimizer.zero_grad(set_to_none=True)
    del optimizer,params,decay,no_decay
    deltas = export(out,model,tok,initial)
    joint.write(out/"training_complete.json",{"success":True,"signature":sig,"steps_completed":total,
               "rows_seen_once":n,"capacity_check":capacity,"max_parameter_change_from_base":deltas,
               "resumed_at_step":start,"all_exported_weights_verified":True})
    joint.write(out/"progress.json",{"state":"complete","step":total,"steps":total,"seen":n,"total_rows":n})
    print("TRAINING COMPLETE",protocol,n,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol",choices=PROTOCOLS)
    with FileLock(str(WORK/"local-training.lock"),timeout=120):
        train(parser.parse_args().protocol)
