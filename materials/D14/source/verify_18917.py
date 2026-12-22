"""Independent score/threshold check for work/montree_grouped_5/eval/baselines_18917.py."""
from pathlib import Path
import csv, hashlib, json, math, sys, re, unicodedata
from collections import Counter
from statistics import mean
def load(p):return json.loads(p.read_bytes())
def rows(f):
    with f.open('r',encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
O=Path('outputs/Baselines_18917')
cfg=load(O/'run.json')
for filename,digest in cfg['output_hashes'].items():assert sha(O/filename)==digest
for key,digest in cfg['input_hashes'].items():assert sha(Path(cfg['input_paths'][key]))==digest
dev,test=[rows(O/(k+'_predictions.csv')) for k in ('dev','test')]
assert len(test)==18917 and len(dev)==7149
assert len(set(r['id'] for r in (dev+test)))==26066
thresholds=rows(O/'thresholds.csv')
scores={(r['method'],r['split']):r for r in rows(O/'metrics.csv')}
for entry in thresholds:
    method=entry['method']
    threshold=float(entry['threshold'])
    by_score=Counter()
    for r in dev:
        by_score[float(r[method+'_score'])]+=2*int(r['label'])-1
    correct=sum(int(r['label'])==0 for r in dev)
    choices=[(correct,math.nextafter(max(by_score),math.inf))]
    for s in sorted(by_score,reverse=True):
        correct+=by_score[s]; choices.append((correct,s))
    assert max(choices)==(int(entry['dev_correct']),threshold)
    for split in ('dev','paws','mn60k','montree','pooled'):
        batch=dev if split=='dev' else test if split=='pooled' else [r for r in test if r['split']==split]
        g=scores[method,split]
        cm=Counter()
        for r in batch:
            y,p=int(r['label']),int(r[method])
            assert p==int(float(r[method+'_score'])>=threshold)
            cm[y,p]+=1
        tn,fp,fn,tp=[cm[i] for i in [(0,0),(0,1),(1,0),(1,1)]]
        assert (tn,fp,fn,tp,tn+tp,len(batch))==tuple(int(g[j]) for j in ('TN','FP','FN','TP','correct','N'))
        assert math.isclose(float(g['ACC']),100*(tp+tn)/len(batch))
        assert math.isclose(float(g['balanced_ACC']),100*mean([tn/(tn+fp),tp/(tp+fn)]))
        assert math.isclose(float(g['macro_F1']),100*mean([2*x/(2*x+fp+fn) for x in [tp,tn]]))
    print(method,'maxima',sum(x[0]==max(choices)[0] for x in choices),'threshold',threshold,flush=True)
def norm(s):return " ".join(unicodedata.normalize('NFKC',s).casefold().split())
def feats(s,char):
    if char:return Counter(s[i:i+n] for n in (3,4,5) for i in range(len(s)-n+1))
    return Counter(re.findall(r'\w+',s))
def each(key):
    with Path(cfg['input_paths'][key]).open(encoding='utf-8-sig') as f:
        for line in f:
            r=json.loads(line);yield r['id'],norm(r['text1']),norm(r['text2'])
sample={}
for name in ('dev','paws','mn60k','montree'):
    for idx,(key,x,y) in enumerate(each(name)):
        if idx%503==0 or idx in [1,2,3,4,5]:sample[key]=(x,y)
gold={r['id']:r for r in dev+test if r['id'] in sample}
for char in (False,True):
    subset=set()
    for x,y in sample.values():
        subset.update(feats(x,char));subset.update(feats(y,char))
    df=Counter()
    n=0
    for _,x,y in each('train'):
        for s in (x,y):
            df.update(subset.intersection(feats(s,char).keys()));n+=1
    assert n==278052
    idf={k:math.log((n+1)/(v+1))+1 for k,v in df.items()}
    def vec(s):
        return {k:v*idf[k] for k,v in feats(s,char).items() if k in idf}
    def length(v):return math.sqrt(math.fsum(e*e for e in v.values()))
    method='char_tfidf' if char else 'word_tfidf'
    for rid,(x,y) in sample.items():
        a,b=vec(x),vec(y)
        norm_product=length(a)*length(b)
        similarity=math.fsum(v*b.get(k,0) for k,v in a.items())/norm_product if norm_product else 0
        assert abs(similarity-float(gold[rid][method+'_score']))<1e-12
    print(method,'manual cosines matched',len(sample),flush=True)
