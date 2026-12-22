"""Fine-tune either multilingual encoder on every row of the same frozen mixture."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / "work"
EFFECTIVE_BATCH = 64
SEED = 42
LR = 2e-5
MIN_CAPACITY = 2048
WEIGHTS = {"mbert":"876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc",
           "xlmr":"6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)


def extend(model, tokenizer, capacity):
    bert = model.config.model_type == "bert"
    emb = (model.bert if bert else model.roberta).embeddings
    orig = emb.position_embeddings
    reserved = 0 if bert else orig.padding_idx+1
    usable = orig.num_embeddings-reserved
    if usable != 512 or capacity < usable:
        raise ValueError("Unexpected base position embedding capacity")
    expanded = torch.nn.Embedding(capacity+reserved,orig.embedding_dim,padding_idx=orig.padding_idx)
    with torch.no_grad():
        expanded.weight[:reserved].copy_(orig.weight[:reserved])
        expanded.weight[reserved:].copy_(orig.weight[reserved:][torch.arange(capacity)%usable])
    assert torch.equal(expanded.weight[:orig.num_embeddings],orig.weight)
    emb.position_embeddings = expanded
    emb.register_buffer("position_ids",torch.arange(capacity+reserved).expand(1,-1),persistent=False)
    emb.register_buffer("token_type_ids",torch.zeros((1,capacity+reserved),dtype=torch.long),persistent=False)
    model.config.max_position_embeddings = capacity+reserved
    model.config.position_extension = {"method":"repeat pretrained usable absolute positions, then fine-tune",
                                        "original_usable":usable,"input_max_length":capacity,"reserved_rows":reserved}
    tokenizer.model_max_length = capacity
    model.config.use_cache = False
    model.config.id2label = {0:"DIFFERENT",1:"SAME_OR_ENTAILED"}
    model.config.label2id = {v:k for k,v in model.config.id2label.items()}
    model.get_input_embeddings().requires_grad_(False)


class TokenRows:
    def __init__(self, kind, split):
        directory = WORK / "joint-tokens" / kind / split
        self.ids = np.memmap(directory/"ids.bin",dtype="<i4",mode="r")
        self.offsets = np.load(directory/"offsets.npy",mmap_mode="r")
        self.starts = np.load(directory/"split_index.npy",mmap_mode="r")
        self.labels = np.load(directory/"labels.npy")
        self.lens = np.diff(self.offsets)
        assert self.offsets[0]==0 and self.offsets[-1]==len(self.ids)
        assert len(self.lens)==len(self.starts)==len(self.labels) and self.lens.min()>0
        self.bert = kind=="mbert"

    def batch(self, indices, pad, capacity):
        lengths = self.lens[indices]
        width = min(capacity,8*math.ceil(int(lengths.max())/8))
        if int(lengths.max())>width:
            raise ValueError("Refusing to truncate a pair")
        ids = np.full((len(indices),width),pad,dtype=np.int64)
        for row,i in enumerate(indices):
            ids[row,:lengths[row]] = self.ids[self.offsets[i]:self.offsets[i+1]]
        positions = np.arange(width)[None,:]
        mask = positions<lengths[:,None]
        inputs = {"input_ids":torch.from_numpy(ids).to("cuda"),"attention_mask":torch.from_numpy(mask).to("cuda")}
        if self.bert:
            segment = (positions>=self.starts[indices,None]) & mask
            inputs["token_type_ids"] = torch.from_numpy(segment.astype(np.int64)).to("cuda")
        labels = torch.as_tensor(self.labels[indices].astype(np.int64),device="cuda")
        return inputs,labels


def capacity_check(model,tok,capacity):
    # Exercise the real encoder on two synthetic segments at its advertised native limit.
    markers = tok.num_special_tokens_to_add(pair=True)
    word = tok("Монгол",add_special_tokens=False)["input_ids"][0]
    first = (capacity-markers)//2
    left = [word]*first
    right = [word]*(capacity-markers-first)
    if model.config.model_type == "bert":
        ids = [tok.cls_token_id,*left,tok.sep_token_id,*right,tok.sep_token_id]
        tt = [0]*(first+2)+[1]*(len(right)+1)
    else:
        ids = [tok.bos_token_id,*left,tok.eos_token_id,tok.eos_token_id,*right,tok.eos_token_id]
        tt = [0]*len(ids)
    assert len(ids)==capacity==len(tt)
    x = torch.tensor([ids],device="cuda")
    model.eval()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        out = model(input_ids=x,attention_mask=torch.ones_like(x),
                    token_type_ids=torch.tensor([tt],device="cuda")).logits.float()
    assert out.shape==(1,2) and torch.isfinite(out).all()
    return {"tokens":capacity,"left_content_tokens":len(left),"right_content_tokens":len(right),
            "special_tokens":markers,"forward_finite":True}


def microbatches(indices, lengths, divisor):
    ordered = indices[np.argsort(-lengths[indices],kind="stable")]
    i = 0
    while i<len(ordered):
        n = lengths[ordered[i]]
        limit = 32 if n<=160 else 16 if n<=384 else 8 if n<=640 else 4 if n<=1024 else 2 if n<=1536 else 1
        stop = min(i+max(1,limit//divisor),len(ordered))
        if n>240:
            while stop>i+1 and lengths[ordered[stop-1]]<n*.55:
                stop-=1
        yield ordered[i:stop]
        i=stop


def checkpoint(path,model,optimizer,signature,step,divisor):
    payload={"signature":signature,"step":step,"divisor":divisor,"optimizer":optimizer.state_dict(),
             "weights":{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
             "rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state()}
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)


def complete_intact(out,signature):
    if not (out/"training_complete.json").exists():
        return False
    done=read(out/"training_complete.json")
    if done.get("signature")!=signature or not done.get("success"):
        raise ValueError("Existing completed run differs from current inputs")
    for name,entry in read(out/"final_manifest.json").items():
        if sha(out/"final"/name)!=entry["sha256"]:
            raise ValueError(f"Changed exported artifact: {name}")
    return True


def train(kind):
    out=ROOT/kind
    out.mkdir(parents=True,exist_ok=True)
    state=WORK/"joint-training"/kind
    state.mkdir(parents=True,exist_ok=True)
    source=WORK/"joint-models"/kind
    # Both real tokenizer audits determine each model's safe input length.
    auditpath=ROOT/f"token_audit_{kind}.json"
    audit=read(auditpath)
    capacity=max(MIN_CAPACITY,128*math.ceil(int(audit["max_pair_tokens"])/128))
    assert all(v["truncated_rows"]==0 for v in audit["splits"].values())
    data_path=WORK/"joint-data"/"manifest.json"
    if sha(source/"model.safetensors")!=WEIGHTS[kind]:
        raise ValueError("Base pretrained weight digest mismatch")
    data=TokenRows(kind,"train")
    n=len(data.labels)
    assert n==audit["splits"]["train"]["rows"] and data.lens.max()<=capacity
    total=math.ceil(n/EFFECTIVE_BATCH)
    order=np.random.default_rng(SEED).permutation(n)
    # Give every row exactly one visit, including the last partial update.
    assert np.array_equal(np.sort(order),np.arange(n))
    signature={"base_sha256":WEIGHTS[kind],"data_manifest_sha256":sha(data_path),"token_audit_sha256":sha(auditpath),
               "implementation_sha256":sha(Path(__file__)),"seed":SEED,"epochs":1,"capacity":capacity,
               "effective_batch":EFFECTIVE_BATCH,"learning_rate":LR,"model":kind,"optimization_steps":total,
               "train_rows":n,"permutation_sha256":hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()}
    if complete_intact(out,signature):
        print("Completed model verified",kind,flush=True)
        return
    set_seed(SEED)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.92)
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True,use_fast=True)
    model,info=AutoModelForSequenceClassification.from_pretrained(
        source,num_labels=2,dtype=torch.float32,local_files_only=True,attn_implementation="sdpa",output_loading_info=True)
    assert model.config.model_type==("bert" if kind=="mbert" else "xlm-roberta")
    missing=[str(k) for k in info.get("missing_keys",())]
    if any(not ("classifier" in k or "pooler" in k) for k in missing):
        raise ValueError(f"Uninitialized encoder parameters: {missing}")
    extend(model,tok,capacity)
    model.to("cuda")
    capacity_result=capacity_check(model,tok,capacity)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    decay=[p for k,p in params.items() if not k.endswith("bias") and "layernorm" not in k.lower()]
    no_decay=[p for k,p in params.items() if k.endswith("bias") or "layernorm" in k.lower()]
    optimizer=torch.optim.AdamW([{"params":decay,"weight_decay":.01},{"params":no_decay,"weight_decay":0}],
                                lr=LR,fused=True)
    counts=np.bincount(data.labels.astype(int),minlength=2)
    weight=torch.tensor(n/(2*counts),device="cuda",dtype=torch.float32)
    write(out/"training_config.json",{**signature,"capacity_check":capacity_result,"labels_0_1":counts.tolist(),
          "loss":"class-weighted cross entropy normalized within each 64-row update","optimizer":"fused AdamW",
          "frozen_word_embeddings":True,"precision":"BF16 autocast, FP32 parameters","cuda":torch.cuda.get_device_name(),
          "uninitialized_task_parameters":missing,"pretrained_origin":str(source),"schedule":"6% linear warmup, cosine decay"})
    cp=state/"resume.pt"
    start=0
    divisor=1
    if cp.exists():
        saved=torch.load(cp,map_location="cpu",weights_only=True,mmap=True)
        if saved["signature"]!=signature or set(saved["weights"])!=set(params):
            raise ValueError("Cannot resume with a different data/model configuration")
        with torch.no_grad():
            for name,p in params.items():
                p.copy_(saved["weights"][name])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        start=int(saved["step"])
        divisor=int(saved["divisor"])
        del saved
    warm=max(1,round(total*.06))
    model.train()
    began=time.perf_counter()
    def update(indices,div):
        denominator=float((n/(2*counts))[data.labels[indices]].sum())
        optimizer.zero_grad(set_to_none=True)
        loss_sum=torch.zeros((),device="cuda")
        for batch in microbatches(indices,data.lens,div):
            x,y=data.batch(batch,tok.pad_token_id,capacity)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(**x).logits.float()
                loss=torch.nn.functional.cross_entropy(logits,y,weight=weight,reduction="sum")/denominator
            loss.backward()
            loss_sum+=loss.detach()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        return loss_sum,norm
    for offset in range(start,total):
        step=offset+1
        indices=order[offset*EFFECTIVE_BATCH:step*EFFECTIVE_BATCH]
        factor=step/warm if step<=warm else .5*(1+math.cos(math.pi*(step-warm)/(total-warm)))
        for g in optimizer.param_groups:
            g["lr"]=LR*factor
        while True:
            try:
                loss,norm=update(indices,divisor)
                break
            except torch.OutOfMemoryError:
                if divisor>=32:
                    raise
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            divisor*=2
            print("Retrying full optimizer update with smaller microbatches",step,divisor,flush=True)
        optimizer.step()
        if step==1 or step%32==0 or step==total:
            elapsed=time.perf_counter()-began
            msg={"state":"training","kind":kind,"step":step,"steps":total,"seen":min(n,step*EFFECTIVE_BATCH),
                 "total_rows":n,"loss":float(loss),"grad_norm":float(norm),"eta_seconds":elapsed/(step-start)*(total-step)}
            write(out/"status.json",msg)
            if step==1 or step%256==0 or step==total:
                print(json.dumps(msg),flush=True)
        if step%512==0 or step==total:
            checkpoint(cp,model,optimizer,signature,step,divisor)
    del optimizer
    model.zero_grad(set_to_none=True)
    model.to("cpu").eval()
    final=out/"final"
    model.save_pretrained(final,save_original_format=False)
    tok.save_pretrained(final)
    with safe_open(str(final/"model.safetensors"),framework="pt") as file:
        for name,p in model.state_dict().items():
            actual=file.get_tensor(name)
            if not torch.equal(p,actual) or not torch.isfinite(actual).all():
                raise ValueError(f"Exported parameter mismatch: {name}")
    manifest={p.name:{"bytes":p.stat().st_size,"sha256":sha(p)} for p in final.iterdir() if p.is_file()}
    write(out/"final_manifest.json",manifest)
    write(out/"training_complete.json",{"state":"complete","success":True,"signature":signature,
          "rows_seen_once":n,"steps_completed":total,"all_exported_weights_verified":True,"capacity_check":capacity_result,
          "resumed_at_step":start,"execution_seconds_since_resume":time.perf_counter()-began})
    write(out/"status.json",{"state":"complete","kind":kind,"step":total,"seen":n})
    print("TRAINING COMPLETE",kind,n,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("mbert","xlmr"))
    kind=parser.parse_args().kind
    with FileLock(str(WORK/"local-training.lock"),timeout=15):
        train(kind)
