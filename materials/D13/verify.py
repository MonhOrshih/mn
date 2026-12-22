"""Recount sentence overlaps and six evaluation runs from anonymized data only."""
import csv, gzip, hashlib, json
from pathlib import Path
from collections import Counter

D = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_bytes())
def stream(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as fp:
        yield from csv.DictReader(fp)
def check(ok, label):
    if not ok:
        raise ValueError(label)

def verify():
    rows=list(stream(D/'split/sentence_index.csv.gz'))
    check(len(rows)==len({x['id'] for x in rows})==110000, 'row count')
    def first(group):
        return {x['text1_sha256'] for x in group}
    def any_side(group):
        return {x[k] for x in group for k in ('text1_sha256','text2_sha256')}
    def pair(x):
        return tuple(sorted((x['text1_sha256'],x['text2_sha256'])))
    def pairs(group):
        return {pair(x) for x in group}
    common=first([x for x in rows if x['source']=='mn60k']) & first([x for x in rows if x['source']=='montree'])
    check(len(common)==22665, 'shared first sentences')
    for key,old in [('old_split',True),('grouped_split',False)]:
        def data(source,split):
            return [x for x in rows if x['source']==source and x[key]==split]
        mt,mv,nt,nv=[data(name,split) for name in ('montree','mn60k') for split in ('train','test')]
        check([len(g) for g in [mt,mv,nt,nv]]==([45000,5000,54000,6000] if old else [45083,4917,54000,6000]), key)
        counts=read(D/'split/text1_only.json')['old' if old else 'D13']
        for name,a,b in [('MT_to_MT',mt,mv),('MN_to_MT',nt,mv),('MT_to_MN',mt,nv),('MN_to_MN',nt,nv),('both_to_MT',mt+nt,mv),('both_to_both',mt+nt,mv+nv),('train_vs_train',nt,mt),('test_vs_test',nv,mv)]:
            af,bf=first(a),first(b)
            check((len(af),len(bf),len(af&bf),sum(x['text1_sha256'] in af for x in b))==
                  tuple(counts[name][i] for i in ['training_or_reference_unique','test_or_compared_unique','shared_unique','rows_matching']),name)
        sides=any_side(mt+nt)
        shared=[len(pairs(mt)&pairs(nt)),len(pairs(mv)&pairs(nv)),len(pairs(mt+nt)&pairs(mv+nv))]
        check(shared==([49,0,14] if old else [56,7,0]), key+' pairs')
        check(sum(bool(sides.intersection(pair(x))) for x in mv+nv)==(9873 if old else 0),key+' endpoints')
        print(key, 'unique matching first sentences',len(first(mt+nt)&first(mv+nv)), 'shared pairs',shared)
    for folder in sorted((D/'runs').glob('seed*/*')):
        rec=read(folder/'result.json')
        p=folder/'predictions.csv.gz'
        with p.open('rb') as f:
            check(hashlib.file_digest(f,'sha256').hexdigest()==rec['predictions_sha256'],str(p))
        records=list(stream(p))
        check(len(records)==len({r['id'] for r in records})==18917,'test count')
        for r in records:
            check((float(r['logit1'])>float(r['logit0']))==int(r['prediction']),r['id'])
            check(int(r['shares_training_sentence'])==int(r['matches_training_pair'])==0,'overlap')
        for s in rec['scores']:
            group=[r for r in records if s['test'] in ('pooled',r['source'])]
            check(len(group)==s['rows'] and sum(r['label']==r['prediction'] for r in group)==s['correct'],s['test'])
        print(folder.parent.name,folder.name,'OK')
if __name__=='__main__':
    verify()
