"""Validate the reference methods, prior models and paired translation study."""
from pathlib import Path
import math, hashlib, json, csv, gzip
from collections import Counter

D = Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def check(ok,label):
    if not ok: raise ValueError(label)
def verify():
    for n,h in json.loads((D/'run.json').read_bytes())['output_hashes'].items():
        check(hashlib.sha256((D/n).read_bytes()).hexdigest()==h,n)
    dev=read(D/'dev_predictions.csv')
    test=read(D/'test_predictions.csv')
    check(len(dev)==7149 and len(test)==18917,'sizes')
    for t in read(D/'thresholds.csv'):
        m=t['method']
        k=m+'_score'
        diff=Counter()
        hits=0
        for r in dev:
            y=int(r['label'])
            hits+=1-y
            diff[float(r[k])]+=2*y-1
        best=hits,math.nextafter(max(diff),math.inf)
        for q in sorted(diff,reverse=True):
            hits+=diff[q]
            best=max(best,(hits,q))
        check(best==(int(t['dev_correct']),float(t['threshold'])),m)
        check(all(int(x[m])==(float(x[k])>=best[1]) for x in dev+test),m)
        print(m,best)
    with gzip.open(D.parent/'dice/legacy_predictions.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
        legacy=list(csv.DictReader(f))
    dups=read(D.parent/'dice/duplicates.csv')
    for file,rows in [('metrics.csv',dev+test),('dice/baseline.csv',read(D.parent/'dice/predictions.csv')),('comparison/metrics.csv',read(D.parent/'comparison/predictions.csv'))]:
        for r in read((D if '/' not in file else D.parent)/file):
            method=r['method'] if 'method' in r else r['model']+'_pred'
            split=r['split']
            if split.startswith("legacy_"):
                suffix=split[7:]
                group=[x for x in legacy if x['split']==suffix or (suffix=='pooled' and x['split'] in ('mn60k','montree'))]
            elif split.startswith(('pooled_','unique_')):
                suffix=split.split('_',1)[1]
                excluded={x['second'] for x in dups if split.startswith('unique_') and x['split']==suffix}
                group=[x for x in rows if x['split'] in ('mn60k','montree' if suffix=='grouped' else 'mt_new') and x['id'] not in excluded]
            else:
                group=[x for x in rows if x['split']==split or (split=='pooled' and x['split'] in ['paws','montree','mn60k'])]
            check(len(group)==int(r.get('N',r.get('n'))),split)
            conf=Counter(x['label']+x[method] for x in group)
            check([conf[v] for v in ['00','01','10','11']]==[int(r[v]) for v in ['TN','FP','FN','TP']],(file,method,split))
            check(abs((conf['00']+conf['11'])*100/len(group)-float(r['ACC']))<1e-8,split)
        print(file,'OK')
    paired=read(D.parent/'dice/paws_per_pair.csv')
    check(len(paired)==7195 and sum(int(r['kept']) for r in paired)==6863,'paired sample')
    check(Counter(r['old_high']+r['new_high'] for r in paired if r['kept']=='1')=={'00':2102,'01':2867,'10':476,'11':1418},'paired thresholds')
    print('PAWS matched translations OK')
if __name__=='__main__':
    verify()
