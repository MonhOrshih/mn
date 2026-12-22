"""Independent cross-split endpoint and unordered pair audit, including PAWS."""
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from prepare import WORK, OUT, MIX, check, sha, serial

def normalize(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC',s).casefold()))

def load(path, pin, source=None):
    check(sha(path), pin, str(path))
    with path.open('rb') as f:
        for line in f:
            row = json.loads(line)
            if source:
                check(row['source'],source,row['id'])
            yield row

def data(rows):
    rows = list(rows)
    pairs = [(normalize(r['text1']),normalize(r['text2'])) for r in rows]
    return {'ids':{r['id'] for r in rows},'groups':{r['group_id'] for r in rows if 'group_id' in r},
            'labels':[r['label'] for r in rows],
            'left':{s for s,t in pairs},'ends':{s for p in pairs for s in p},'pairs':pairs,
            'unordered':{tuple(sorted(pair)) for pair in pairs}}

def overlap(a,b):
    return {'shared_row_ids':len(a['ids']&b['ids']), 'shared_group_ids':len(a['groups']&b['groups']),
            'same_left_sentence_count':len(a['left']&b['left']),
            'shared_sentences':len(a['ends']&b['ends']),
            'shared_unordered_pairs':len(a['unordered']&b['unordered']),
            'right_rows_with_shared_endpoint':sum(bool(s in a['ends'] or t in a['ends']) for s,t in b['pairs']),
            'right_rows_with_shared_unordered_pair':sum(tuple(sorted(pair)) in a['unordered'] for pair in b['pairs'])}

def within_test(parts):
    grouped=defaultdict(list)
    for part in parts:
        for pair,y in zip(part['pairs'],part['labels'],strict=True):
            grouped[tuple(sorted(pair))].append(y)
    n=sum(map(len,grouped.values()))
    return {'rows':n,'distinct_unordered_pairs':len(grouped),'extra_occurrences':n-len(grouped),
            'normalized_pairs_with_multiple_labels':sum(len(set(labels))>1 for labels in grouped.values())}

def main():
    manifest=json.loads((OUT/'manifest.json').read_bytes())
    pins=manifest['input_pins']
    train_rows=list(load(OUT/f'{MIX}.jsonl',manifest['merged_train']['data_sha256']))
    sources=('paws','montree','mn60k')
    train={k:data(r for r in train_rows if r['source']==k) for k in sources}
    train['all']=data(train_rows)
    del train_rows
    test={'paws':data(load(WORK/'paws-mn-corrected/paws-test.jsonl',pins['paws_test'],'paws')),
          'montree':data(load(OUT/'test.jsonl',manifest['splits']['test']['sha256'],'montree')),
          'mn60k':data(load(WORK/'xlmr-three-corpora/mn60k/test.jsonl',pins['mn60k_test'],'mn60k')),
          'paws_dev':data(load(WORK/'montree-2141/validation/paws.jsonl',pins['paws_dev'],'paws'))}
    train_test={f'{k}_train_vs_{t}':overlap(a,b) for k,a in train.items() for t,b in test.items()}
    for k,v in train_test.items():
        if k.startswith(('montree_train','mn60k_train')) or k.endswith(('_vs_montree','_vs_mn60k')):
            check(sum(v.values()),0,k)
    extra={f'{k}_vs_{t}':overlap(test[k],test[t]) for k,t in [('paws_dev','paws'),('mn60k','montree'),('paws','mn60k'),('paws','montree')]}
    baseline_test=set(r['id'] for r in load(WORK/'montree-50k/split/test.jsonl',pins['baseline_montree_test'],'montree'))
    new_test=test['montree']['ids']
    transitions={'kept_in_test':len(baseline_test&new_test),'test_to_train':len(baseline_test-new_test),
                 'train_to_test':len(new_test-baseline_test),'kept_in_train':50000-len(baseline_test|new_test)}
    audit={'normalization':manifest['normalization'],'train_test':train_test,'within_evaluation':extra,
           'mt_transition_counts':transitions, 'mt_split_fraction':len(new_test)/50000,
           'within_test_by_corpus':{k:within_test([test[k]]) for k in sources},
           'within_test_all':within_test([test[k] for k in sources])}
    serial(OUT/'audit.json',audit)
    print(json.dumps({k:v for k,v in {**train_test,**extra}.items() if any(v.values())},indent=2))
    print(transitions)

if __name__=='__main__':
    main()
