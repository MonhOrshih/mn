from pathlib import Path
from collections import Counter
from itertools import groupby
from statistics import mean,stdev
import json,hashlib,csv,math,gzip
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
D=Path('outputs/Comparison_prior_3');base=Path('outputs/Baselines_18917')
cfg=json.loads((D/'run.json').read_bytes())
r=read(D/'predictions.csv')
assert len(r)==len(set(i['id'] for i in r))==26066
key={i['id']:(i['split'],i['pair_sha256'],i['label']) for i in r}
for s in ['dev','test']:
 ref=read(base/(s+'_predictions.csv'))
 assert len(ref)==(7149 if s=='dev' else 18917)
 assert all(key[q['id']]==(q['split'],q['pair_sha256'],q['label']) for q in ref)
for tag in ('dev','paws','mn60k','montree'):
 p=Path(cfg['paths'][tag]);assert sha(p)==cfg['inputs'][tag]
 for l in p.read_bytes().splitlines():
  i=json.loads(l)
  pair=hashlib.sha256(json.dumps([i['text1'],i['text2']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
  assert key[i['id']]==(tag,pair,str(i['label']))
for m in ['bert','mini']:
 dev=[(float(i[m+'_cosine']),int(i['label'])) for i in r if i['split']=='dev']
 best=num=sum(1-y for _,y in dev);t=math.nextafter(max(x for x,y in dev),math.inf)
 for v,subset in groupby(sorted(dev,reverse=True),key=lambda x:x[0]):
  num+=sum(2*y-1 for _,y in subset)
  if num>best:best=num;t=v
 assert t==cfg['models'][m]['threshold']
 assert all(math.isfinite(float(i[m+'_cosine'])) and (float(i[m+'_cosine'])>=t)==int(i[m+'_pred']) for i in r)
 for line in read(D/'metrics.csv'):
  if line['model']!=m:continue
  split=line['split']
  hits=[(int(i['label']),int(i[m+'_pred'])) for i in r if (i['split']!='dev' if split=='pooled' else i['split']==split)]
  tn,fp,fn,tp=[hits.count(x) for x in [(0,0),(0,1),(1,0),(1,1)]]
  for n,val in zip(['TN','FP','FN','TP','correct','n','ACC','balanced_ACC','macro_F1'],[tn,fp,fn,tp,tn+tp,len(hits),100*(tn+tp)/len(hits),50*(tn/(tn+fp)+tp/(tp+fn)),100*(tn/(tn+tn+fp+fn)+tp/(tp+tp+fn+fp))]):
   assert abs(float(line[n])-val)<1e-9
 print(m,'threshold',t,'correct on dev',best)
Q=Path('outputs/MonTree_grouped_epoch5/826c9c770c87d729')
for model in ['mbert','xlmr']:
 for seed in [42,43,44]:
  f=Q/f'seed{seed}/evaluation/{model}/paws_montree_mn60k/predictions.csv.gz'
  with gzip.open(f,'rt',encoding='utf-8-sig') as z:
   vals=list(csv.DictReader(z))
   assert len(vals)==len(set(v['id'] for v in vals))==18917
   assert all(key[v['id']]==(v['source'],v['pair_sha256'],v['label']) and v['source']!='dev' for v in vals)
   for s in ['paws','mn60k','montree','pooled']:
    nums=[v for v in vals if s=='pooled' or v['source']==s]
    b=next(b for b in read(base/'reference_models.csv') if b['split']==s and b['method']==model and int(b['seed'])==seed)
    assert sum(v['prediction']==v['label'] for v in nums)==int(b['correct'])
    assert [sum(v['label']+v['prediction']==x for v in nums) for x in ['00','01','10','11']]==[int(b[x]) for x in ['TN','FP','FN','TP']]
print('Verified 2 new models and six archived runs against the same inputs.')
