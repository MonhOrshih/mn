"""Build a text-free, paired feature table from the original workspace. Not required to rerun analysis.py."""
from pathlib import Path
import csv, json, math, gzip, hashlib, re, unicodedata
from collections import Counter
H=Path(__file__).resolve().parent
W=H.parents[1]/"work"
E=H.parent/"MonTree-50k-epoch5/targeted/evaluation"
receipt=json.loads((E/"manifest.json").read_bytes())
sig=receipt["inputs"]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h):
    assert sha(p)==h, p
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]
def words(s):
    return re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold())
def dice(a,b):
    return 2*sum((Counter(a)&Counter(b)).values())/(len(a)+len(b)) if a or b else 1.
def endpoints(r):
    return [words(r[k]) for k in ("text1","text2")]
def digest(r):
    return hashlib.sha256(json.dumps([r['text1'],r['text2']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def get_margin(r,which):
    d=float(r[which+"_logit1"])-float(r[which+"_logit0"])
    assert math.isfinite(d) and int(r[which+"_prediction"])==int(d>0)
    return d

source=E/"predictions.csv.gz"
assert sha(source)==receipt["files"][source.name]=="573a9dcbe2f147142ce0558a314905ecb6cdeb6a0e2f2d64a000c3c988016e45"
pred={}
with gzip.open(source,"rt",encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        k=(r['split'],r['dataset'],r['id'],r['model'])
        assert k not in pred
        pred[k]=r
assert len(pred)==52298
parts=[
    ('dev','paws','montree-2141/validation/paws.jsonl',sig['validation_sha256']),
    ('test','paws','paws-mn-corrected/paws-test.jsonl',sig['test_sha256']['paws']),
    ('test','mn60k','xlmr-three-corpora/mn60k/test.jsonl',sig['test_sha256']['mn60k']),
    ('test','montree','montree-50k/split/test.jsonl',sig['test_sha256']['montree'])]
en_hash={'dev':'d824d550aa48c312967c89b102573f3452a62463a1d61e9eb840ed6ca996fe21',
         'test':'03d236378ee4e2e034399f29cf3cc6b35602b219926136f2ae8072f6440d226d'}
out=[]
parents=[]
seen={}
def root(i):
    while i!=parents[i]:
        parents[i]=parents[parents[i]]
        i=parents[i]
    return i
def link(i,tag):
    j=seen.setdefault(tag,i)
    a,b=root(i),root(j)
    parents[max(a,b)]=min(a,b)
for split,ds,file,h in parts:
    if ds=="paws":
        english={int(e['id'].split(':')[-1]):e for e in read(W/f"paws-en-official/data/{split}.jsonl",en_hash[split])}
    for r in read(W/file,h):
        i=len(out)
        parents.append(i)
        a,b=endpoints(r)
        assert a and b and r['source']==ds
        for side in (a,b):
            link(i,('mn',tuple(side)))
        if ds=="paws":
            en=english[int(r['id'].split(':')[-1])]
            assert en['label']==r['label']
            for side in endpoints(en):
                link(i,('en',tuple(side)))
        if r.get('group_id'):
            link(i,('group',r['group_id']))
        key=('validation' if split=='dev' else 'test',ds,r['id'])
        x,m=[pred.pop((*key,model)) for model in ('xlmr','mbert')]
        assert digest(r)==x['pair_sha256']==m['pair_sha256'] and r['label']==int(x['label'])==int(m['label'])
        assert x["shares_training_sentence"]==m["shares_training_sentence"]
        n=len(a)+len(b)
        nums=lambda s:Counter(re.findall(r"\d+", " ".join(s)))
        out.append(dict(split=split,corpus=ds,id=r['id'],pair_sha256=x['pair_sha256'],label=r['label'],
                        group=0,unseen=1-int(x["shares_training_sentence"]),identical=int(a==b),
                        x=get_margin(x,'baseline'),m=get_margin(m,'baseline'),
                        xt=get_margin(x,'candidate'),mt=get_margin(m,'candidate'),
                        dice=dice(a,b),bigram=dice(list(zip(a,a[1:])),list(zip(b,b[1:]))),
                        length_gap=abs(len(a)-len(b))/n,log_length=math.log(n),digits_differ=int(nums(a)!=nums(b))))
assert not pred
for i,r in enumerate(out):
    r['group']=root(i)
    assert r['split']==out[root(i)]['split']
assert [len({r['group'] for r in out if r['split']==s}) for s in ('dev','test')]==[1605,4909]
with (H/"features.csv.gz").open("wb") as buf:
    import io
    with gzip.GzipFile(fileobj=buf, mode="wb",mtime=0) as z, io.TextIOWrapper(z,encoding="utf8",newline="") as f:
        wt=csv.DictWriter(f,fieldnames=list(out[0]))
        wt.writeheader()
        wt.writerows(out)
meta={'features_sha256':sha(H/'features.csv.gz'),'source_sha256':sha(source),'inputs':sig,'english_sha256':en_hash}
(H/'provenance.json').write_text(json.dumps(meta,indent=2),encoding="utf8")
for s in ('dev','test'):
    rows=[r for r in out if r['split']==s]
    print(s,len(rows),len({r['group'] for r in rows}),Counter((r['corpus'],r['identical'],r['dice']>=0.8,r['label']) for r in rows if r['corpus']=='paws'))
    print('both wrong',sum((r['x']>0)==(r['m']>0)!=r['label'] for r in rows))
