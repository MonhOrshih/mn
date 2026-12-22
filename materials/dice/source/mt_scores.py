"""Compute paired-corpus baselines for grouped and revised positive-only MonTree. Run in original project root."""
from pathlib import Path
import gzip, csv, json, re, unicodedata, hashlib, collections, sys
import numpy as np
import sklearn, scipy
from sklearn.feature_extraction.text import TfidfVectorizer
W=Path('work')
O=Path('outputs')
D=O/'Dice_MN60k_MonTree_PAWS'
D.mkdir(exist_ok=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
    with p.open(encoding='utf-8-sig') as inp:
        for line in inp: yield json.loads(line)
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def words(s):return re.findall(r'\w+',norm(s))
def dice(a,b):
    return 2*sum((collections.Counter(a)&collections.Counter(b)).values())/(len(a)+len(b)) if a or b else 1.
def write(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]); c.writeheader();c.writerows(rows)
def threshold(sim,true):
    # Maximize Dev accuracy at observed scores and an all-negative boundary. Break ties at largest threshold.
    vals, inv=np.unique(sim,return_inverse=True)
    npos=np.bincount(inv,weights=true)
    nneg=np.bincount(inv,weights=1-true)
    hits=np.r_[0.,nneg.cumsum()]+np.r_[npos[::-1].cumsum()[::-1],0.]
    choices=np.r_[vals,np.nextafter(vals[-1],np.inf)]
    i=np.flatnonzero(hits==max(hits))[-1]
    assert int(((sim>=choices[i])==true).sum())==hits[i]
    return float(choices[i])
def summary(method,split,y,pred):
    a,b,c,d=np.bincount(2*y+pred,minlength=4).tolist()
    return dict(method=method,split=split,N=len(y),correct=a+d,TN=a,FP=b,FN=c,TP=d,ACC=100*(a+d)/len(y),
        balanced_ACC=50*(a/(a+b)+d/(c+d)),positive_F1=200*d/(2*d+b+c),macro_F1=100*(a/(2*a+b+c)+d/(2*d+b+c)))

S=W/'montree_grouped_5/split'
Q=O/'MonTree_grouped_epoch5/826c9c770c87d729'
train=S/'paws_montree_mn60k.jsonl'
files={'dev':W/'montree-2141/validation/paws.jsonl','paws':W/'paws-mn-corrected/paws-test.jsonl',
       'mn60k':W/'xlmr-three-corpora/mn60k/test.jsonl','montree':S/'test.jsonl'}
paths={k:sha(f) for k,f in dict(train=train,**files).items()}
rc=json.loads((S/'paws_montree_mn60k_receipt.json').read_bytes())
assert paths['train']==rc['data_sha256']=='6cbd838e41ebff46c65ffd6e529913da551878ab3b13c39aab97f934e9874c4f'
assert rc['rows']==139026 and paths['dev']=='2aad0eb3fdea130a2b8b2de3cc01dced84e245c13520ac2649308ffa1b958ad6'
files['mt_new']=O/'MonTree_positive_4917_v1/test.jsonl'
assert sha(files['mt_new'])==json.loads((files['mt_new'].parent/'checks.json').read_bytes())['files']['test.jsonl']
base=O/'Baselines_18917'
assert json.loads((base/'run.json').read_bytes())['input_hashes']==paths
paths['mt_new']=sha(files['mt_new'])
rows=[(k,r) for k,f in files.items() for r in records(f)]
groups=np.array([k for k,r in rows])
y=np.array([int(r['label']) for k,r in rows])
dev=groups=='dev';test=~dev
assert dev.sum()==7149 and test.sum()==23834
a,b=([norm(r[k]) for _,r in rows] for k in ('text1','text2'))
sims={'word_dice':np.array([dice(words(l),words(r)) for l,r in zip(a,b)])}

def sentences():
    for row in records(train):
        for key in ('text1','text2'): yield norm(row[key])
# Each training sentence occurrence is a document. No test or validation document contributes to the IDF.
vocab={}
for method,params in [('word_tfidf',dict(analyzer='word',token_pattern=r'(?u)\b\w+\b')),('char_tfidf',dict(analyzer='char',ngram_range=(3,5)))]:
    # Stream exact document frequencies to avoid a large train matrix in memory.
    analyze=TfidfVectorizer(lowercase=False,**params).build_analyzer()
    df=collections.Counter()
    for n,sentence in enumerate(sentences(),1):
        df.update(set(analyze(sentence)))
        if n%100000==0: print(method,n,'training documents',flush=True)
    assert n==278052
    keys=sorted(df)
    weights=np.log((1.+n)/(1.+np.fromiter((df[k] for k in keys),np.float64,count=len(keys))))+1.
    del df
    vec=TfidfVectorizer(norm='l2',lowercase=False,vocabulary=keys,**params)
    vec.idf_=weights
    assert np.array_equal(vec.idf_,weights)
    vocab[method]=len(keys)
    del keys,weights
    sim=[]
    for pos in range(0,len(a),512):
        A=vec.transform(a[pos:pos+512]); B=vec.transform(b[pos:pos+512])
        sim.extend(np.asarray(A.multiply(B).sum(axis=1)).ravel())
    sims[method]=np.clip(np.round(np.array(sim),12),0.,1.)
    print(method,vocab[method],flush=True)
    del vec
cuts={k:threshold(score[dev],y[dev]) for k,score in sims.items()}
pred={k:(score>=cuts[k]).astype(int) for k,score in sims.items()}


def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pair(r):return tuple(sorted(' '.join(words(r[k])) for k in ('text1','text2')))
def metric(m,k,rs):
 yy=np.array([int(r['label']) for r in rs]);xx=np.array([int(r[m]) for r in rs])
 if yy.min()==1:
  n=len(rs);s=int(xx.sum())
  return dict(method=m,split=k,N=n,correct=s,TN=0,FP=0,FN=n-s,TP=s,ACC=s*100/n,balanced_ACC='NA',positive_F1=200*s/(n+s),macro_F1='NA')
 return summary(m,k,yy,xx)
methods=list(cuts)
assert {r['method']:float(r['threshold']) for r in read(base/'thresholds.csv')}==cuts
data=[dict(split=k,id=r['id'],label=r['label'],**{m+'_score':float(sims[m][i]) for m in methods},**{m:int(pred[m][i]) for m in methods}) for i,(k,r) in enumerate(rows)]
previous={r['id']:r for file in ('dev_predictions.csv','test_predictions.csv') for r in read(base/file)}
for item,(k,rr) in zip(data,rows):
 old=previous[item['id']]
 if k=='mt_new' and old['label']=='0':continue
 assert all(float(old[col])==item[col] for col in ['label',*methods,*[m+'_score'for m in methods]])
 assert old['pair_sha256']==hashlib.sha256(json.dumps([rr['text1'],rr['text2']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
dsets={k:[x for x in data if x['split']==k] for k in files}
results=[];dups=[];overlap=[]
for k,items in dsets.items():
 for m in methods:results.append(metric(m,k,items))
 for c in [0,1,'all']:
  sub=[r['word_dice_score'] for r in items if c=='all' or r['label']==c]
  if sub:overlap.append(dict(split=k,label=c,N=len(sub),mean=np.mean(sub),median=np.median(sub),high=sum(v>=.8 for v in sub),equal_one=sub.count(1),high_percent=100*sum(v>=.8 for v in sub)/len(sub)))
for group,k in [('grouped','montree'),('positive','mt_new')]:
 mix=dsets['mn60k']+dsets[k]
 byid={r['id']:pair(r) for tag,r in rows if tag in ('mn60k',k)}
 keep=[];seen={}
 for r in mix:
  p=byid[r['id']]
  if p in seen:
   assert int(seen[p]['label'])==r['label']
   dups.append(dict(split=group,first=seen[p]['id'],second=r['id'],label=r['label']))
  else:keep.append(r);seen[p]=r
 assert len(mix)==10917 and len(keep)==10910
 for m in methods:
  results.append(metric(m,'pooled_'+group,mix));results.append(metric(m,'unique_'+group,keep))
legacy=[r for r in read(O/'Review_evidence/predictions.csv') if r['split'] in ('mn60k','montree')]
assert len(legacy)==11000
for k in ('mn60k','montree','pooled'):
 for m in methods:results.append(metric(m,'legacy_'+k,[r for r in legacy if k=='pooled' or r['split']==k]))
write('baseline.csv',results);write('predictions.csv',data);write('overlap.csv',overlap);write('duplicates.csv',dups)
(D/'baseline_config.json').write_text(json.dumps(dict(inputs=paths,thresholds=cuts,legacy_thresholds=read(O/'Review_evidence/thresholds.csv'),python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,legacy_predictions_sha256=sha(O/'Review_evidence/predictions.csv')),indent=2))
print('Done',cuts)
