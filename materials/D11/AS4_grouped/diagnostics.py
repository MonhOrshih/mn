"""Post-hoc error decomposition. Uses fixed outputs only, no-fitting step."""
import numpy as np
import csv, gzip, json
from pathlib import Path
D=Path(__file__).resolve().parent
with gzip.open(D/'features.csv.gz','rt',encoding='utf8') as f:
    R=list(csv.DictReader(f))
with (D/'decisions.csv').open(encoding='utf-8-sig',newline='') as f:
    P=list(csv.DictReader(f))
assert all((r['id'],r['corpus'],r['label'])==(p['id'],p['dataset'],p['label']) for r,p in zip(R,P,strict=True))
def export(name,tbl):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tbl[0]))
        w.writeheader()
        w.writerows(tbl)
def a(k,d=float):
    return np.array([r[k] for r in R],dtype=d)
dev=a('split',str)=='dev'
test=~dev
pa=a('corpus',str)=='paws'
y=a('label',int)
x,m,xt,mt=[a(k)>0 for k in ('x','m','xt','mt')]
eq=a('m')+a('x')>0
stack=np.array([int(p["stack4"]) for p in P])
same=a('identical',int)>0
high=a('dice')>=.8
g=a('group',int)
wrong=(x!=y)&(m!=y)
persist=wrong&(xt!=y)&(mt!=y)
both=(x==y)&(m==y)
def count(mask):
    return int(mask.sum())
sets={'test':test,'paws':test&pa,'mn60k':test&(a('corpus',str)=='mn60k'),
      'montree':test&(a('corpus',str)=='montree'),'unseen':test&(a('unseen',int)==1),'dev':dev}
for lab in (0,1):
    for flag in (False,True):
        sets['PAWS_'+('high' if flag else 'low')+'_'+str(lab)]=test&pa&~same&(high==flag)&(y==lab)
sets['PAWS_identical']=test&pa&same
tbl=[]
for k,A in sets.items():
    tbl.append(dict(group=k,n=count(A),both_correct=count(A&both),different=count(A&(x!=m)),
                    both_wrong=count(A&wrong),both_fp=count(A&wrong&(y==0)),
                    both_fn=count(A&wrong&(y==1)),all_four_wrong=count(A&persist),
                    extra_recovers_at_least_one=count(A&wrong&~persist),
                    stack4_rescues=count(A&wrong&(stack==y)),stack4_loses=count(A&both&(stack!=y)),
                    equal_errors=count(A&(eq!=y)),equal_error_share_both_wrong_pct=100*count(A&wrong)/count(A&(eq!=y))))
export("shared_errors.csv",tbl)
export("review_ids.csv",[dict(dataset=r['corpus'],id=r['id'],group=r['group'],kind="FP" if y[i]==0 else "FN",
                               word_dice=r['dice'],same_normalized=r['identical'],all_four_wrong=int(persist[i]),
                               stack4_fixed=int(stack[i]==y[i])) for i,r in enumerate(R) if test[i] and wrong[i]])
assert count(persist&test)==752 and count(test&wrong)==990
cfg=json.loads((D/"design.json").read_bytes())
# Paired difference of changes in XLM-R recall between high/low word Dice.
# Re-sample PAWS components before partitioning by label and word Dice.
rows=[]
for split,mask in [('PAWS_test',pa&test),('PAWS_dev',pa&dev)]:
    levels,inv=np.unique(g[mask],return_inverse=True)
    n=len(levels)
    for label in [0,1]:
        table=[]
        row=dict(group=split,label=label)
        for flag,name in [(True,'high'),(False,'low')]:
            sel=mask&(high==flag)&(y==label)&~same
            delta=(xt==y).astype(int)-(x==y).astype(int)
            row.update({name+'_n':count(sel),name+'_before':count(sel&(x==y)),name+'_after':count(sel&(xt==y)),
                        name+'_delta_pp':100*delta[sel].mean()})
            table.append(np.bincount(inv,weights=sel[mask],minlength=n))
            table.append(np.bincount(inv,weights=(delta*sel)[mask],minlength=n))
        values=np.stack(table,axis=1)
        rng=np.random.default_rng(cfg['seed'])
        reps=cfg['bootstrap']
        sims=[]
        for j in range(0,reps,128):
            h,d,l,e=values[rng.integers(0,n,(min(128,reps-j),n))].sum(axis=1).T
            sims.extend(100*(d/h-e/l))
        lo,hi=np.quantile(sims,[.025,.975])
        row.update(high_minus_low_delta_pp=row['high_delta_pp']-row['low_delta_pp'],
                   cluster_low95=lo,cluster_high95=hi)
        print(row)
        rows.append(row)
export('overlap_changes.csv',rows)
