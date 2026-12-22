"""Verify original archived predictions and the fresh reverse passes. Export text-free rows."""
from pathlib import Path
import csv,gzip,json,hashlib,io
D=Path(__file__).resolve().parent
F=D.parent/'AS4_grouped'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with (gzip.open(p,'rt',encoding='utf-8-sig') if p.suffix=='.gz' else p.open('r',encoding='utf-8-sig')) as s:
        return list(csv.DictReader(s))
def main():
    h=json.loads((F/'provenance.json').read_bytes())
    assert sha(F/'features.csv.gz')==h['features_sha256']
    assert sha(F/'decisions.csv')=='84ade042088b05da8effeac14319bbb1a12265841e202fb1761df5d798019978'
    r=load(F/'features.csv.gz')
    q=load(F/'decisions.csv')
    rows=[]
    meta={'input':h,'stacked_decisions':sha(F/'decisions.csv'),'reverse_passes':{},
          'precision':'Original FP32 checkpoint, SDPA CUDA BF16, unchanged tokenization, cap 2000, no truncation',
          'gpu':'NVIDIA GeForce RTX 5060 Laptop GPU','torch':'2.8.0+cu128'}
    for split in ['dev','test']:
        x,m=[D/f"{kind}_{split}.csv.gz" for kind in ['xlmr','mbert']]
        aa,bb=load(x),load(m)
        for base,score,orig,key in [(x,aa,'xlmr','x'),(m,bb,'mbert','m')]:
            meta['reverse_passes'][base.name]=dict(sha256=sha(base),n=len(score),max_tokens=max(int(a['pair_tokens']) for a in score),
                identical_token_rows=sum(int(a['same_encoded']) for a in score))
        for a,b,d,f in zip(aa,bb,[t for t in r if t['split']==split],[t for t in q if t['split']==split],strict=True):
            assert a['id']==b['id']==d['id']==f['id'] and a['pair_sha256']==b['pair_sha256']==d['pair_sha256']
            assert a['reverse_pair_sha256']==b['reverse_pair_sha256']
            assert f['label']==d['label'] and f['group']==d['group'] and d['corpus']==f['dataset']
            for t,k in ((a,'x'),(b,'m')):
                assert float(d[k])==float(t['forward'])
                assert float(t['reverse'])==float(t['reverse1'])-float(t['reverse0'])
                assert int(t['pair_tokens'])<=2000
                if int(t['same_encoded']):assert t['forward']==t['reverse']
            rows.append(dict(split=split,dataset=d['corpus'],id=d['id'],cluster=d['group'],label=d['label'],unseen=d['unseen'],
                pair_hash=d['pair_sha256'],reversed_hash=a['reverse_pair_sha256'],
                x_ab=a['forward'],x_ba=a['reverse'],m_ab=b['forward'],m_ba=b['reverse'],stack4=f['stack4']))
    dest=D/'paired.csv.gz'
    with dest.open('wb') as w,gzip.GzipFile(fileobj=w,mode='wb',mtime=0) as z,io.TextIOWrapper(z,encoding='utf8',newline='') as txt:
        out=csv.DictWriter(txt,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    meta['paired_sha256']=sha(dest)
    (D/'sources.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(len(rows),'verified')
if __name__=='__main__':main()
