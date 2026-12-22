"""One reverse pass with the original project code, data, BF16 mode and checkpoints."""
import sys,csv,json,hashlib,gzip,time,gc
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parents[1]/'work'
sys.path.insert(0,str(W/'montree-50k/targeted5'))
from common5 import native,mt,base,BENCH,sha,FileLock
E=D.parent/'MonTree-50k-epoch5/targeted/evaluation'
J=D.parent/'AS4_grouped'
receipt=json.loads((E/'manifest.json').read_bytes())
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def main():
    t=time.perf_counter()
    meta=json.loads((J/"provenance.json").read_bytes())
    check(sha(J/'features.csv.gz')==meta['features_sha256'],'feature hash mismatch')
    check(sha(E/'predictions.csv.gz')==meta['source_sha256']==receipt['files']['predictions.csv.gz'],'forward hash')
    for p in (W/'no-paws-grid/evaluate.py',D.parent/'PAWS-SNLI-MonTree/evaluate_joint.py'):
        check(sha(p)==receipt['inputs']['code_sha256'][p.name],p)
    splits={'dev':mt.old_grid.load_rows(mt.old_grid.split_specs(True)),'test':mt.old_grid.load_rows(BENCH)}
    check([len(a) for a in splits.values()]==[7149,19000],'rows')
    with gzip.open(J/'features.csv.gz','rt',encoding='utf8') as z:
        features={(r['split'],r['id']):r for r in csv.DictReader(z)}
    print("Inputs verified, starting GPU",flush=True)
    import torch
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 GPU required')
    torch.set_float32_matmul_precision("highest")
    print(torch.__version__,torch.cuda.get_device_name(0),flush=True)
    for model,field in [('xlmr','x'),('mbert','m')]:
        run,identity=base(model)
        check(identity['model_sha256']==receipt['inputs']['models'][model]['baseline_sha256'],'weights')
        with gzip.open(E/'predictions.csv.gz','rt',encoding='utf-8-sig') as z:
            archived={(('dev' if r['split']=='validation' else 'test'),r['id']):r for r in csv.DictReader(z) if r['model']==model}
        for split,rows in splits.items():
            dest=D/f"{model}_{split}.csv.gz"
            if dest.exists():
                print('Already saved',dest,flush=True)
                continue
            rev=[dict(r,text1=r['text2'],text2=r['text1']) for r in rows]
            print(f"{model} {split} {len(rev)} reversed pairs {time.perf_counter()-t:.1f} s",flush=True)
            result=native.encoder_outputs(rev,run,model,identity['capacity'])
            out=[]
            for r,v,back in zip(rows,rev,result,strict=True):
                k=split,r['id']
                a=archived[k]
                f=features[k]
                check(r['source']==a['dataset']==f['corpus'] and r['label']==int(a['label'])==int(f['label']),'label or source')
                check(native.pair_digest(r)==a['pair_sha256']==f['pair_sha256'],'pair alignment')
                diff=float(a['baseline_logit1'])-float(a['baseline_logit0'])
                check(diff==float(f[field]) and int(diff>0)==int(a['baseline_prediction']),'forward score')
                check(int(a['pair_tokens'])==back['pair_tokens']<=2000,'length mismatch')
                swapped=back['logit1']-back['logit0']
                same=int(a['forwarded_sha256']==back['forwarded_sha256'])
                out.append(dict(id=r['id'],pair_sha256=a['pair_sha256'],reverse_pair_sha256=native.pair_digest(v),
                                pair_tokens=back['pair_tokens'],same_encoded=same,forward=diff,reverse=swapped,
                                reverse0=back['logit0'],reverse1=back['logit1'],reverse_hash=back['forwarded_sha256']))
            tmp=dest.with_suffix('.partial')
            with gzip.open(tmp,'wt',encoding='utf8',newline="") as stream:
                w=csv.DictWriter(stream,fieldnames=list(out[0]))
                w.writeheader();w.writerows(out)
            tmp.replace(dest)
            print("Saved",dest.name,"duration",round(time.perf_counter()-t,1),"same",sum(r['same_encoded'] for r in out),
                  "same flips",sum(r['same_encoded'] and (r['forward']>0)!=(r['reverse']>0) for r in out),
                  "max length",max(r['pair_tokens'] for r in out),flush=True)
            del result,out,rev
            gc.collect()
            torch.cuda.empty_cache()
        del archived
    print("Done",time.perf_counter()-t,flush=True)
if __name__=='__main__':
    with FileLock(str(W/'local-training.lock'),timeout=2):
        main()
