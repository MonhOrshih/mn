"""Recalculate the two-order experiment from paired margins. No model files needed."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np
from scipy.stats import binomtest
D=Path(__file__).resolve().parent
plan=json.loads((D/'plan.json').read_bytes())
src=D/'paired.csv.gz'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((D/'sources.json').read_bytes())['paired_sha256']
with gzip.open(src,'rt',encoding='utf8') as f:
    rows=list(csv.DictReader(f))
def col(k,dtype=float):return np.array([r[k] for r in rows],dtype=dtype)
def write(name,items):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(items[0]))
        wr.writeheader()
        wr.writerows(items)
x,xb,m,mb=[col(k) for k in ('x_ab','x_ba','m_ab','m_ba')]
assert np.isfinite(np.stack([x,xb,m,mb])).all()
ds=col('dataset',str)
test=col('split',str)=='test'
dev=~test
groups=col('cluster',int)
y=col('label',int)
assert len(rows)==len({(r['split'],r['id']) for r in rows})==26149
assert not set(groups[dev]) & set(groups[test])
assert np.unique(groups[dev]).size==1605 and np.unique(groups[test]).size==4909
paws=test&(ds=='paws')
subsets={'test':test,'dev':dev,'paws':paws,'mn60k':test&(ds=='mn60k'),'montree':test&(ds=='montree'),
         'unseen':test&(col('unseen',int)==1)}
assert [int(z.sum()) for z in subsets.values()]==[19000,7149,8000,6000,5000,9127]
def both(x,xb,m,mb):
    return ((x+m)+(xb+mb))>0
def select(x,xb,m,mb):
    return np.where((x>0)!=(m>0),both(x,xb,m,mb),x+m>0)
p=dict(xlmr=x>0,xlmr_reverse=xb>0,xlmr_sym=x+xb>0,mbert=m>0,mbert_reverse=mb>0,mbert_sym=m+mb>0,
       mean=x+m>0,mean_reverse=xb+mb>0,stack4=col('stack4',int).astype(bool),sym=both(x,xb,m,mb),
       selective=select(x,xb,m,mb))
assert np.array_equal(p['sym'],both(xb,x,mb,m))
assert [int(np.sum(test&(p[k]==y))) for k in ('xlmr','mbert','mean','stack4')]==[17122,17009,17307,17313]
assert np.all(p['sym']==((x+xb)+(m+mb)>0))
dis=p['xlmr']!=p['mbert']
u=dis.astype(int)
forward_passes={'xlmr':1,'xlmr_reverse':1,'xlmr_sym':2,'mbert':1,'mbert_reverse':1,'mbert_sym':2,
                'mean':2,'mean_reverse':2,'stack4':4,'sym':4}
reverse_choice=select(xb,x,mb,m)
stats=[]
flip=[]
def count(mask):return int(mask.sum())
for title,A in subsets.items():
    for name,v in p.items():
        correct=count(A&(v==y))
        fp=count(A&v&(y==0))
        fn=count(A&~v&(y==1))
        assert correct+fp+fn==A.sum()
        passes=2*count(A)+2*count(A&dis) if name=='selective' else forward_passes[name]*count(A)
        stats.append(dict(split=title,method=name,n=count(A),correct=correct,accuracy_pct=100*correct/count(A),
                   FP=fp,FN=fn,example_model_passes=passes))
        if title in ('test','dev'):
            print(title,name,correct,round(100*correct/count(A),3),fp,fn,passes)
    for name,b in [('xlmr',p['xlmr_reverse']),('mbert',p['mbert_reverse']),('mean',p['mean_reverse']),
                   ('sym',both(xb,x,mb,m)),('selective',reverse_choice)]:
        v=p[name]
        flip.append(dict(split=title,method=name,n=count(A),changed=count(A&(v!=b)),
                    change_pct=100*count(A&(v!=b))/count(A),zero_to_one=count(A&~v&b),one_to_zero=count(A&v&~b)))
write("scores.csv",stats)
write("order_changes.csv",flip)
comps=[('sym','mean'),('sym','stack4'),('xlmr_sym','xlmr'),('mbert_sym','mbert'),('selective','mean'),('selective','sym'),('sym','xlmr')]
compare=[]
for title,A in subsets.items():
    block,inv=np.unique(groups[A],return_inverse=True)
    n=len(block)
    wins=np.stack([(p[a][A]==y[A]).astype(int)-(p[b][A]==y[A]).astype(int) for a,b in comps])
    mat=np.stack([np.bincount(inv),*[np.bincount(inv,weights=v) for v in wins]],axis=1)
    times=plan['cluster_replicates']
    rng=np.random.default_rng(plan["seed"])
    boot=np.empty((times,len(comps)))
    for i in range(0,times,100):
        s=mat[rng.integers(0,n,(min(times-i,100),n))].sum(axis=1)
        boot[i:i+len(s)]=100*s[:,1:]/s[:,0:1]
    lows,highs=np.quantile(boot,[.025,.975],axis=0)
    for j,(a,b) in enumerate(comps):
        w=count(wins[j]==1)
        l=count(wins[j]==-1)
        pv=binomtest(w,w+l).pvalue if w+l else 1.
        compare.append(dict(split=title,method=a,reference=b,n=count(A),clusters=n,fixed=w,lost=l,net=w-l,
           delta_pp=100*(w-l)/count(A),ci95_low=lows[j],ci95_high=highs[j],mcnemar_exact_unadjusted=pv))
        if title=='test':print(a,b,w,l,round(lows[j],3),round(highs[j],3),round(pv,6))
write('comparisons.csv',compare)
decisions=[]
for i,r in enumerate(rows):
    decisions.append(dict(split=r['split'],dataset=r['dataset'],id=r['id'],label=r['label'],group=r['cluster'],
        **{k:int(v[i]) for k,v in p.items()},selective_passes=2+2*int(dis[i])))
write("decisions.csv",decisions)
write("changed.csv",[r for r in decisions if r['split']=='test' and r['mean']!=r['sym']])
