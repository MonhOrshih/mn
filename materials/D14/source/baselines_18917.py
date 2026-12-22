"""Reproduce reference methods for the aligned 18,917-pair benchmark. Run in original project root."""
from pathlib import Path
import gzip, csv, json, re, unicodedata, hashlib, collections, sys
import numpy as np
import sklearn, scipy
from sklearn.feature_extraction.text import TfidfVectorizer
W=Path('work')
O=Path('outputs')
D=O/'Baselines_18917'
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
rows=[(k,r) for k,f in files.items() for r in records(f)]
groups=np.array([k for k,r in rows])
y=np.array([int(r['label']) for k,r in rows])
dev=groups=='dev';test=~dev
assert dev.sum()==7149 and test.sum()==18917
a,b=([norm(r[k]) for _,r in rows] for k in ('text1','text2'))
sims={'word_dice':np.array([dice(words(l),words(r)) for l,r in zip(a,b)])}

ids=[r['id'] for k,r in rows]
ph=[hashlib.sha256(json.dumps([r['text1'],r['text2']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest() for k,r in rows]
assert len(set(ids))==len(rows) and collections.Counter(groups)==dict(dev=7149,paws=8000,mn60k=6000,montree=4917)
assert np.bincount(y[test]).tolist()==[7535,11382] and np.bincount(y[groups=='montree']).tolist()==[71,4846]
gold={ids[i]:(groups[i],int(y[i]),ph[i]) for i in np.flatnonzero(test)}
checks={};ref_summary=[]
for model in ('xlmr','mbert'):
    for seed in (42,43,44):
        folder=Q/f'seed{seed}/evaluation/{model}/paws_montree_mn60k'
        result=json.loads((folder/'result.json').read_bytes())
        cp=result['checkpoint']
        assert (cp['seed'],cp['model'],cp['epochs'],cp['train_rows'],cp['train_sha256'])==(seed,model,5,139026,paths['train'])
        assert result['test_sha256']=={k:paths[k] for k in ('paws','mn60k','montree')}
        assert result['split_policy']=='aligned' and result['split_manifest_sha256']==sha(S/'manifest.json')
        preds=folder/'predictions.csv.gz'
        assert sha(preds)==result['predictions_sha256']
        found={}
        with gzip.open(preds,'rt',encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                key=row['id']
                assert key not in found and gold[key]==(row['source'],int(row['label']),row['pair_sha256'])
                assert int(row['shares_training_sentence'])==0 and int(row['matches_training_pair'])==0
                found[key]=int(row['prediction'])
        assert found.keys()==gold.keys()
        checks[model+str(seed)]=dict(verified_rows=len(found),predictions_sha256=sha(preds))
        for sp in ('paws','mn60k','montree','pooled'):
            ix=np.flatnonzero(test if sp=='pooled' else groups==sp)
            metrics=summary(model,sp,y[ix],np.array([found[ids[i]] for i in ix]))
            check=next(r for r in result['scores'] if r['test']==sp)
            assert metrics['correct']==check['correct'] and abs(metrics['balanced_ACC']-check['balanced_accuracy_pct'])<1e-9
            ref_summary.append(dict(seed=seed,**metrics))
write('reference_models.csv',ref_summary)
print('All 6 trials verified',len(gold),'test pairs.',flush=True)
del gold,found,rows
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

results=[]
for method,v in pred.items():
    for split in list(files)+['pooled']:
        ix=test if split=='pooled' else groups==split
        results.append(summary(method,split,y[ix],v[ix]))
    print(method,cuts[method],results[-1],flush=True)
write('metrics.csv',results)
write('thresholds.csv',[dict(method=k,threshold=t,dev_n=int(dev.sum()),dev_correct=int((pred[k][dev]==y[dev]).sum())) for k,t in cuts.items()])
for which,ix in [('test',test),('dev',dev)]:
    write(which+'_predictions.csv',[dict(split=groups[i],id=ids[i],pair_sha256=ph[i],label=int(y[i]),
            **{k+'_score':scores[i] for k,scores in sims.items()},**{k:int(v[i]) for k,v in pred.items()}) for i in np.flatnonzero(ix)])
out=dict(input_hashes=paths,input_paths={k:f.as_posix() for k,f in dict(train=train,**files).items()},
    test_reference_checks=checks,fit_pairs=139026,fit_documents=278052,vocabulary=vocab,python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
    tfidf='All training sentence occurrences, smooth IDF ln((1+n)/(1+df))+1, raw TF, L2 cosine rounded to 12 decimals, char ngrams 3 to 5 or word unigrams.',
    rule='Maximize accuracy on 7149 PAWS Dev pairs, highest threshold on ties; >= threshold predicts 1. Word Dice uses multiset counts.',
    split_policy='aligned',script_sha256=sha(Path(__file__)),output_hashes={f.name:sha(f) for f in D.glob('*.csv')})
(D/'run.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
