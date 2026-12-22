from pathlib import Path
from statistics import mean,stdev
import csv,zipfile
from collections import Counter
D=Path('outputs/Dice_MN60k_MonTree_PAWS')
B=Path('outputs/Baselines_18917')
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
s=read(B/'reference_models.csv')
out=[]
for model in ('xlmr','mbert'):
 for k in ('mn60k','montree','pooled_grouped'):
  scores=[]
  for seed in ['42','43','44']:
   xx=[r for r in s if r['seed']==seed and r['method']==model and r['split'] in (('montree','mn60k') if k=='pooled_grouped' else [k])]
   t,f,n,p=[sum(int(r[c]) for r in xx) for c in ('TN','FP','FN','TP')]
   vals=[100*(t+p)/(t+p+f+n),50*(t/(t+f)+p/(p+n)),100*(t/(2*t+f+n)+p/(2*p+f+n))]
   scores.append(vals);out.append([model,k,seed,*vals])
  for fun in (mean,stdev):out.append([model,k,fun.__name__,*[fun(x) for x in zip(*scores)]])
with (D/'encoder_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
 wr=csv.writer(f);wr.writerow(['model','split','seed','ACC','balanced_ACC','macro_F1']);wr.writerows(out)
q=read(D/'predictions.csv')
assert len(q)==7149+8000+6000+4917*2
for row in read(D/'baseline.csv'):
 k=row['split']
 if k.startswith('legacy_') or k.startswith('unique_'):continue
 keys={'pooled_grouped':['mn60k','montree'],'pooled_positive':['mn60k','mt_new']}.get(k,[k])
 tt=Counter(r['label']+r[row['method']] for r in q if r['split'] in keys)
 assert all(tt[ij]==int(row[h]) for ij,h in zip(['00','01','10','11'],['TN','FP','FN','TP']))
 assert abs(100*(tt['00']+tt['11'])/tt.total()-float(row['ACC']))<1e-9
pa=read(D/'paws_per_pair.csv');assert len(pa)==7195
assert Counter(r['old_high']+r['new_high'] for r in pa if r['kept']=='1')=={'00':2102,'01':2867,'10':476,'11':1418}
print('Checks passed.')
