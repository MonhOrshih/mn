"""Fit only on PAWS Dev, then evaluate the unchanged rules on the existing benchmark."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
from pathlib import Path
import csv,json,gzip,hashlib,math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest

D=Path(__file__).resolve().parent
cfg=json.loads((D/"design.json").read_bytes())
src=D/"features.csv.gz"
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((D/"provenance.json").read_bytes())['features_sha256']
with gzip.open(src,'rt',encoding='utf8',newline="") as f:
    rows=list(csv.DictReader(f))
def col(key,dtype=float):
    return np.array([r[key] for r in rows],dtype=dtype)
def save(name,table):
    with (D/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
s=col('split',str)
ds=col("corpus",str)
g=col('group',int)
y=col('label',int)
dev=s=='dev'
test=s=='test'
assert dev.sum()==7149 and test.sum()==19000
assert not set(g[dev])&set(g[test])
assert np.all(ds[dev]=='paws')
dev_idx=np.flatnonzero(dev)
test_idx=np.flatnonzero(test)
score_keys=['x','m','xt','mt']
scores=np.column_stack([col(c) for c in score_keys])
x,m,xt,mt=scores.T
px=x>0
pm=m>0
dis=px!=pm
assert dis[dev].sum()==1006 and dis[test].sum()==1889
text_keys=['dice','bigram','length_gap','log_length','digits_differ']
text=np.column_stack([col(c) for c in text_keys])
direction=2*px.astype(int)-1
gate_base=np.column_stack((abs(x),abs(m),direction))
gate_names=['abs_x','abs_m','direction_x']
gate_text=np.column_stack([gate_base,text,direction[:,None]*text])
methods={
    "gate_scores":(gate_base,gate_names),
    "gate_text":(gate_text,gate_names+text_keys+['direction_x*'+k for k in text_keys])
}
for count in (2,4):
    features=np.column_stack([scores[:,:count],text,*[scores[:,[i]]*text for i in range(count)]])
    names=score_keys[:count]+text_keys+[a+'*'+b for a in score_keys[:count] for b in text_keys]
    methods['stack'+str(count)]=features,names

def folds(indices):
    # Group assignment depends on group size and the fixed seed, never on outcomes.
    ids,n=np.unique(g[indices],return_counts=True)
    rng=np.random.default_rng(cfg['seed'])
    rank=np.lexsort((rng.random(len(ids)),-n))
    size=np.zeros(5,dtype=int)
    which=np.full(len(rows),-1,dtype=int)
    for j in rank:
        k=size.argmin()
        size[k]+=n[j]
        which[ids[j]]=k
    for k in range(5):
        mask=which[g[indices]]==k
        train,valid=indices[~mask],indices[mask]
        assert not set(g[train])&set(g[valid])
        yield train,valid

def fit(X,target,train,penalty):
    assert dev[train].all()
    a=X[train]
    mu=a.mean(axis=0)
    sd=a.std(axis=0)
    sd[sd<1e-10]=1.
    Z=np.column_stack([np.ones(len(a)),(a-mu)/sd])
    t=target[train].astype(float)
    def loss(w):
        z=Z@w
        err=np.logaddexp(0,z).sum()-t@z+penalty/2*(w[1:]@w[1:])
        grad=Z.T@(expit(z)-t)
        grad[1:]+=penalty*w[1:]
        return err,grad
    b=minimize(loss,np.zeros(Z.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-12,'gtol':1e-8,'maxiter':1000})
    if not b.success:
        raise ValueError(b.message)
    return dict(intercept=b.x[0],coefficients=b.x[1:].tolist(),mean=mu.tolist(),scale=sd.tolist(),penalty=penalty)

def logits(X,model,idx):
    return model['intercept']+((X[idx]-model['mean'])/model['scale'])@model['coefficients']

def tune_and_fit(key,idx,tag):
    X,names=methods[key]
    is_gate=key.startswith("gate")
    t=(y==px) if is_gate else y
    keep=lambda a:a[dis[a]] if is_gate else a
    losses=[]
    for lam in cfg['penalty_grid']:
        total=0.
        n=0
        for a,b in folds(idx):
            a,b=keep(a),keep(b)
            pred=logits(X,fit(X,t,a,lam),b)
            total+=np.logaddexp(0,(1.-2*t[b])*pred).sum()
            n+=len(b)
        assert n==len(keep(idx))
        losses.append((total/n,lam))
    _,penalty=min(losses)
    for err,lam in losses:
        cv.append(dict(method=key,outer=tag,penalty=lam,n=n,inner_log_loss=err,selected=int(penalty==lam)))
    model=fit(X,t,keep(idx),penalty)
    model.update(features=names,n=n)
    return model

def decide(key,model,idx):
    v=logits(methods[key][0],model,idx)
    if key.startswith("gate"):
        return np.where(v>0,px[idx],pm[idx])
    return v>0

pred={"xlmr":px,"mbert":pm,"equal":(x+m)>0}
fold_id=np.full(len(y),-1)
cv=[]
trained={}
for key in methods:
    p=np.full(len(y),-1)
    for num,(train,hold) in enumerate(folds(dev_idx),1):
        mod=tune_and_fit(key,train,str(num))
        p[hold]=decide(key,mod,hold)
        fold_id[hold]=num
    assert np.all(p[dev]>=0)
    trained[key]=tune_and_fit(key,dev_idx,"refit")
    pred[key]=p
# Persist the frozen parameters before scoring the benchmark.
(D/"fitted.json").write_text(json.dumps(trained,indent=2,allow_nan=False),encoding="utf8")
for key in methods:
    pred[key][test]=decide(key,trained[key],test_idx)
    if key.startswith("gate"):
        assert np.all(pred[key][~dis]==px[~dis])
save("selection.csv",cv)
pos=(y==1)
neg=(y==0)
unseen=col("unseen",int).astype(bool)
ident=col("identical",int).astype(bool)
overlap=text[:,0]>=.8
paws=test&(ds=="paws")
groups={"all_test":test,"Dev_OOF":dev,"paws":paws,"mn60k":test&(ds=="mn60k"),
        "montree":test&(ds=="montree"),"unseen":test&unseen,"disagree_test":test&dis,
        "disagree_dev":dev&dis,"PAWS_high":paws&overlap&~ident,"PAWS_low":paws&~overlap&~ident,
        "PAWS_identical":paws&ident}
summ=[]
def gains(mask,p,b):
    w=int((mask&(p==y)&(b!=y)).sum())
    l=int((mask&(p!=y)&(b==y)).sum())
    return w,l
for title,mask in groups.items():
    for key,p in pred.items():
        n=mask.sum()
        corr=int((mask&(p==y)).sum())
        fp=int((mask&neg&(p==1)).sum())
        fn=int((mask&pos&(p==0)).sum())
        assert n==corr+fp+fn
        w,l=gains(mask,p,pred["equal"])
        rescue=int((mask&~dis&(px!=y)&(p==y)).sum())
        harm=int((mask&~dis&(px==y)&(p!=y)).sum())
        summ.append(dict(group=title,method=key,n=n,correct=corr,acc_pct=100*corr/n,FP=fp,FN=fn,
                         fixed_vs_equal=w,lost_vs_equal=l,net_vs_equal=w-l,
                         both_wrong_rescued=rescue,both_right_lost=harm))
        if title in ['all_test','Dev_OOF','paws','unseen']:
            print(title,key,corr,round(100*corr/n,3),fp,fn,w,l,rescue,harm,flush=True)
save("scores.csv",summ)
assert np.sum(test&(pred['equal']==y))==17307
assert np.sum(test&(px==y))==17122
assert np.sum(test&~dis&(px!=y))==990
assert np.sum(test&~dis&(px==y))==16121
records=[]
for i,r in enumerate(rows):
    records.append(dict(split=r['split'],dataset=r['corpus'],id=r['id'],group=g[i],outer_fold=fold_id[i],
                        label=y[i],**{k:int(v[i]) for k,v in pred.items()}))
save("decisions.csv",records)

# Draw entire components, jointly for both methods. Dev estimates are for fixed OOF predictions.
comparisons=[('gate_text','equal'),('gate_text','gate_scores'),('stack4','stack2'),
             ('stack4','equal'),('stack2','equal'),('equal','xlmr'),('stack4','xlmr'),('gate_text','xlmr')]
contrasts=[]
for title in ('all_test','Dev_OOF','paws','unseen'):
    mask=groups[title]
    cluster,mapping=np.unique(g[mask],return_inverse=True)
    diffs=np.stack([(pred[a][mask]==y[mask]).astype(int)-(pred[b][mask]==y[mask]).astype(int)
                    for a,b in comparisons],axis=1)
    n=len(cluster)
    sn=np.bincount(mapping)
    sums=np.stack([np.bincount(mapping,weights=q) for q in diffs.T],axis=1)
    rng=np.random.default_rng(cfg["seed"])
    reps=cfg["bootstrap"]
    boot=np.empty((reps,len(comparisons)))
    for j in range(0,reps,128):
        k=min(128,reps-j)
        ix=rng.integers(0,n,(k,n))
        boot[j:j+k]=100*sums[ix].sum(axis=1)/sn[ix].sum(axis=1)[:,None]
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    for j,(a,b) in enumerate(comparisons):
        w,l=gains(mask,pred[a],pred[b])
        pv=binomtest(w,w+l,.5).pvalue if w+l else 1.
        contrasts.append(dict(group=title,method=a,reference=b,clusters=n,n=int(mask.sum()),
                              fixed=w,lost=l,net=w-l,delta_pp=100*(w-l)/mask.sum(),
                              cluster_lo95=lo[j],cluster_hi95=hi[j],mcnemar_unadjusted=pv))
        if title=='all_test':
            print(a,b,w-l,round(lo[j],4),round(hi[j],4))
save("comparisons.csv",contrasts)
