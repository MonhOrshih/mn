"""Freeze two human annotations, calibrate char TF-IDF, then compare three methods.

All preparation commands use Python's standard library. Only evaluate imports
the existing experiment environment's torch and transformers packages.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT = Path(os.environ.get('EXPERIMENT_ROOT', '.'))
MODEL_DIRS = {
    'mbert': EXPERIMENT / 'outputs/PAWS-original/mbert/paws_mn60k/final',
    'xlmr': EXPERIMENT / 'outputs/PAWS-original/xlmr/paws_montree_mn60k/final',
}
TFIDF_SPEC = {
    'normalization': 'Unicode NFKC, casefold, whitespace collapse',
    'analyzer': 'character', 'ngram_min': 3, 'ngram_max': 5,
    'term_frequency': 'raw count', 'idf': 'ln((1+N)/(1+df))+1',
    'vector_normalization': 'L2', 'similarity': 'cosine; zero vector yields 0',
    'fit_text': 'calibration sentence1 and sentence2 ONLY',
    'threshold_rule': 'predict1 iff cosine >= threshold',
    'threshold_selection': 'maximum calibration accuracy; highest threshold on ties',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_candidates(rows):
    require(bool(rows), 'Candidates must not be empty.')
    ids, group_splits, text_splits, pair_ids = set(), {}, {}, {}
    for row in rows:
        for field in ('id', 'group_id', 'split', 'text1', 'text2', 'source_url'):
            require(isinstance(row.get(field), str) and bool(row[field].strip()),
                    f'Missing nonempty string {field}: {row.get("id")}')
        require(row['id'] not in ids, f'Duplicate id: {row["id"]}')
        ids.add(row['id'])
        require(row['split'] in ('calibration', 'test'), 'Split must be calibration or test.')
        group = row['group_id']
        require(group_splits.get(group, row['split']) == row['split'],
                f'Group crosses calibration/test: {group}')
        group_splits[group] = row['split']
        texts = [normalized(row['text1']), normalized(row['text2'])]
        require(all(texts), f'Empty normalized sentence: {row["id"]}')
        for text in texts:
            require(text_splits.get(text, row['split']) == row['split'],
                    f'Sentence crosses calibration/test: {row["id"]}')
            text_splits[text] = row['split']
        pair = tuple(sorted(texts))
        require(pair not in pair_ids, f'Duplicate normalized unordered pair: {row["id"]}')
        pair_ids[pair] = row['id']
        # Prelabels and predictions must not be part of the blind candidate file.
        require(not any(k in row for k in ('label', 'prediction', 'gold_label', 'expected_label')),
                f'Candidate exposes a label or model response: {row["id"]}')
    require(set(group_splits.values()) == {'calibration', 'test'}, 'Need both splits.')


def annotation_map(document, expected_sha, candidate_ids):
    reviewer = document.get('reviewer_id')
    require(isinstance(reviewer, str) and reviewer.strip(), 'Missing human reviewer_id.')
    require(document.get('independent') is True, 'Reviewer must attest independent annotation.')
    require(document.get('model_predictions_seen') is False, 'Reviewer must be blind to predictions.')
    require(document.get('candidates_sha256') == expected_sha, 'Annotation candidate hash mismatch.')
    rows = document.get('annotations')
    require(isinstance(rows, list), 'Missing annotations list.')
    result = {}
    for row in rows:
        identity = row.get('id')
        require(identity in candidate_ids and identity not in result, f'Unknown/duplicate annotation: {identity}')
        label = row.get('label')
        require((type(label) is int and label in (0, 1)) or label == 'uncertain',
                f'Unfinished/invalid annotation: {identity}')
        result[identity] = label
    require(set(result) == candidate_ids, 'Every candidate needs a label from both reviewers.')
    return result


def agreement(first, second, ids):
    n = len(ids)
    counts_a = Counter(str(first[i]) for i in ids)
    counts_b = Counter(str(second[i]) for i in ids)
    equal = sum(first[i] == second[i] for i in ids)
    observed = equal / n if n else None
    expected = sum(counts_a[k] * counts_b[k] for k in ('0', '1', 'uncertain')) / (n*n) if n else None
    kappa = (observed - expected) / (1 - expected) if n and expected < 1 else None
    return {'n': n, 'agreements': equal, 'disagreements': n-equal,
            'agreement_fraction': observed, 'reviewer_a_counts': dict(counts_a),
            'reviewer_b_counts': dict(counts_b), 'cohen_kappa': kappa,
            'kappa_expected_agreement': expected}


def freeze(args):
    source = Path(args.candidates)
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    validate_candidates(rows)
    candidate_sha = sha(source)
    overlap = load(args.overlap_report)
    require(overlap.get('status') == 'passed', 'Historical overlap audit must pass first.')
    require(overlap.get('candidates_sha256') == candidate_sha, 'Overlap report candidate hash mismatch.')
    require(overlap.get('normalized_pair_overlap') == 0, 'Historical normalized pairs overlap.')
    require(bool(overlap.get('checked_against')), 'Overlap report must name checked historical data.')
    documents = [load(args.reviewer_a), load(args.reviewer_b)]
    ids = {r['id'] for r in rows}
    first, second = [annotation_map(d, candidate_sha, ids) for d in documents]
    require(documents[0]['reviewer_id'].strip().casefold() != documents[1]['reviewer_id'].strip().casefold(),
            'Two distinct human reviewers are required.')
    disputed = {i for i in ids if first[i] != second[i] or first[i] == 'uncertain'}
    decisions, adjudicator = {}, None
    if args.adjudications:
        adjudication = load(args.adjudications)
        require(adjudication.get('candidates_sha256') == candidate_sha, 'Adjudication candidate hash mismatch.')
        adjudicator = adjudication.get('adjudicator_id')
        require(isinstance(adjudicator, str) and adjudicator.strip(), 'Missing adjudicator_id.')
        for item in adjudication.get('decisions', []):
            identity, label = item.get('id'), item.get('label')
            require(identity in disputed and identity not in decisions, 'Invalid/duplicate adjudication id.')
            require((type(label) is int and label in (0, 1)) or label == 'exclude', 'Invalid adjudication label.')
            require(isinstance(item.get('reason'), str) and item['reason'].strip(), 'Adjudication needs reason.')
            decisions[identity] = item
    require(set(decisions) == disputed, f'Unresolved disputed/uncertain pairs: {sorted(disputed-set(decisions))}')
    frozen, excluded = [], []
    for row in rows:
        decision = decisions.get(row['id'])
        label = decision['label'] if decision else first[row['id']]
        if label == 'exclude':
            excluded.append({'id': row['id'], 'reason': decision['reason']})
        else:
            frozen.append(dict(row, label=label, label_basis='adjudicated' if decision else 'two_reviewers_agree'))
    for split in ('calibration', 'test'):
        subset = [r for r in frozen if r['split'] == split]
        require({r['label'] for r in subset} == {0, 1}, f'{split} must retain both labels.')
    all_ids = [r['id'] for r in rows]
    binary_ids = [i for i in all_ids if first[i] != 'uncertain' and second[i] != 'uncertain']
    result = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'candidates_sha256': candidate_sha,
              'reviewer_ids': [d['reviewer_id'] for d in documents], 'adjudicator_id': adjudicator,
              'source_hashes': {str(p): sha(p) for p in (args.candidates,args.reviewer_a,args.reviewer_b,args.overlap_report)},
              'agreement_three_categories': agreement(first, second, all_ids),
              'agreement_binary_complete_subset': agreement(first, second, binary_ids),
              'kappa_definition': 'unweighted Cohen kappa; categories0/1/uncertain for all pairs; separate binary subset excludes any uncertain annotation; undefined when expected agreement=1',
              'pairs_with_any_uncertain': sum(first[i]=='uncertain' or second[i]=='uncertain' for i in all_ids),
              'adjudicated_count':len(decisions), 'adjudications':list(decisions.values()), 'excluded':excluded,
              'split_counts': {s:dict(Counter(str(r['label']) for r in frozen if r['split']==s)) for s in ('calibration','test')},
              'rows':frozen}
    if args.adjudications:
        result['source_hashes'][str(args.adjudications)] = sha(args.adjudications)
    write_new(args.output, result)
    print(json.dumps({'frozen':str(args.output), 'sha256':sha(args.output), 'counts':result['split_counts'],
                      'agreement':result['agreement_three_categories']}, ensure_ascii=False))


def grams(text):
    text = normalized(text)
    return Counter(text[i:i+n] for n in (3,4,5) for i in range(len(text)-n+1))


def fit_idf(rows):
    df, count = Counter(), 0
    for row in rows:
        for key in ('text1','text2'):
            df.update(grams(row[key]).keys())
            count += 1
    return {gram:math.log((1+count)/(1+frequency))+1 for gram,frequency in sorted(df.items())}


def vector(text, idf):
    weights = {g:n*idf[g] for g,n in grams(text).items() if g in idf}
    norm = math.sqrt(sum(w*w for w in weights.values()))
    return {g:w/norm for g,w in weights.items()} if norm else {}


def similarity(row, idf):
    first, second = vector(row['text1'],idf), vector(row['text2'],idf)
    return max(0.0,min(1.0,sum(weight*second.get(gram,0.0) for gram,weight in first.items())))


def metrics(rows, predictions):
    require(len(rows)==len(predictions) and bool(rows), 'Metrics require the same nonempty test pairs.')
    counts = Counter({k:0 for k in ('tn','fp','fn','tp')})
    for row, prediction in zip(rows,predictions):
        require(type(prediction) is int and prediction in (0,1), 'Invalid prediction.')
        counts[{(0,0):'tn',(0,1):'fp',(1,0):'fn',(1,1):'tp'}[(row['label'],prediction)]] += 1
    return dict(n=len(rows),correct=counts['tn']+counts['tp'],accuracy_pct=100*(counts['tn']+counts['tp'])/len(rows),**counts)


def calibrate(args):
    frozen = load(args.frozen)
    require(frozen.get('schema_version') == 1 and len(frozen.get('reviewer_ids',[])) == 2, 'Use freeze first.')
    calibration = [r for r in frozen['rows'] if r['split']=='calibration']
    require({r['label'] for r in calibration} == {0,1}, 'Calibration needs both labels.')
    idf = fit_idf(calibration)
    require(bool(idf), 'Calibration has no character n-grams.')
    scores = [similarity(row,idf) for row in calibration]
    thresholds = sorted({0.0, *scores, math.nextafter(max(scores),math.inf)})
    correct_at = lambda threshold: sum(int(score>=threshold)==row['label'] for row,score in zip(calibration,scores))
    threshold = max(thresholds,key=lambda t:(correct_at(t),t))
    result = {'schema_version':1, 'frozen_sha256':sha(args.frozen), 'specification':TFIDF_SPEC,
              'threshold':threshold, 'idf':idf, 'calibration_ids':[r['id'] for r in calibration],
              'calibration_metrics':metrics(calibration,[int(s>=threshold) for s in scores]),
              'candidate_threshold_count':len(thresholds), 'created_utc':datetime.now(timezone.utc).isoformat()}
    write_new(args.output,result)
    print(json.dumps({'calibrated':str(args.output),'threshold':threshold,'calibration_metrics':result['calibration_metrics']}))


def transformer_predict(rows, path, device):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).to(device).eval()
    require(model.config.id2label=={0:'not_paraphrase',1:'paraphrase'}, 'Unexpected checkpoint labels.')
    limit = model.config.position_extension['input_max_length']
    require(limit==2000,'Unexpected input capacity.')
    predictions, details = [], []
    with torch.inference_mode():
        for row in rows:
            encoding = tokenizer(row['text1'].strip(),row['text2'].strip(),return_tensors='pt',truncation=False,verbose=False)
            length = int(encoding['input_ids'].shape[1])
            require(length<=limit, f'Pair {row["id"]} exceeds {path.name} capacity; no silent truncation.')
            require({0,1}.issubset(encoding.sequence_ids(0)), f'Missing encoded sentence in {row["id"]}')
            logits=model(**encoding.to(device)).logits[0].detach().cpu()
            require(bool(torch.isfinite(logits).all()),'Nonfinite model output.')
            prediction=int(float(logits[1])>float(logits[0]))
            predictions.append(prediction)
            details.append({'id':row['id'],'prediction':prediction,'tokens':length,
                            'logit0':float(logits[0]),'logit1':float(logits[1])})
    del model
    if device=='cuda':
        torch.cuda.empty_cache()
    return predictions,details


def evaluate(args):
    frozen, baseline = load(args.frozen), load(args.tfidf)
    require(baseline.get('frozen_sha256') == sha(args.frozen), 'Frozen labels changed after calibration.')
    require(baseline.get('specification') == TFIDF_SPEC, 'Unexpected baseline method.')
    require(len(frozen.get('reviewer_ids',[]))==2,'Two human reviewers required.')
    rows = [r for r in frozen['rows'] if r['split']=='test']
    require({r['label'] for r in rows}=={0,1}, 'Test needs both labels.')
    require(set(baseline['calibration_ids']).isdisjoint(r['id'] for r in rows), 'Calibration/test id overlap.')
    output = Path(args.output_dir)
    require(not output.exists(), 'Use a new output directory; previous test results must not be overwritten.')
    for name,path in MODEL_DIRS.items():
        require(path.is_dir(),f'Missing {name} checkpoint: {path}')
    config = {'created_utc':datetime.now(timezone.utc).isoformat(), 'frozen_sha256':sha(args.frozen),
              'tfidf_sha256':sha(args.tfidf),'script_sha256':sha(__file__), 'device':args.device,
              'test_ids':[r['id'] for r in rows], 'model_paths':{k:str(v) for k,v in MODEL_DIRS.items()},
              'model_files':{k:{f:sha(v/f) for f in ('config.json','tokenizer_config.json','tokenizer.json','model.safetensors')} for k,v in MODEL_DIRS.items()},
              'classifier_rule':'predict1 iff logit1>logit0; ties predict0', 'input_capacity':2000,
              'truncation':False, 'primary_metric':'correct/total pairs; also FP and FN',
              'baseline_specification':TFIDF_SPEC,'baseline_threshold':baseline['threshold']}
    write_new(output/'run_config.json',config)
    scores = [similarity(row,baseline['idf']) for row in rows]
    predictions = {'tfidf':[int(score>=baseline['threshold']) for score in scores]}
    details = {'tfidf':[{'id':row['id'],'cosine':score,'prediction':pred} for row,score,pred in zip(rows,scores,predictions['tfidf'])]}
    for name,path in MODEL_DIRS.items():
        predictions[name],details[name] = transformer_predict(rows,path,args.device)
    result = {'n':len(rows),'config_sha256':sha(output/'run_config.json'),
              'results':{name:metrics(rows,preds) for name,preds in predictions.items()},
              'agreement_three_categories':frozen['agreement_three_categories'],
              'agreement_binary_complete_subset':frozen['agreement_binary_complete_subset'],
              'split_counts':frozen['split_counts'],
              'caveat':'Small pilot on selected source groups; no universal superiority claim.'}
    write_new(output/'summary.json',result)
    write_new(output/'predictions.json',{'rows':rows,'methods':details})
    with (output/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['method','n','correct','accuracy_pct','fp','fn','tn','tp'])
        writer.writeheader()
        for name in ('mbert','xlmr','tfidf'):
            writer.writerow(dict(method=name,**result['results'][name]))
    print(json.dumps(result,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('freeze',help='Require real independent labels and overlap audit before freezing.')
    for flag in ('candidates','reviewer-a','reviewer-b','overlap-report','output'):
        p.add_argument('--'+flag,required=True)
    p.add_argument('--adjudications')
    p.set_defaults(action=freeze)
    p=commands.add_parser('calibrate',help='Fit IDF and threshold on calibration sentences/labels only.')
    for flag in ('frozen','output'):
        p.add_argument('--'+flag,required=True)
    p.set_defaults(action=calibrate)
    p=commands.add_parser('evaluate',help='Run fixed methods on the same frozen final test rows.')
    for flag in ('frozen','tfidf','output-dir'):
        p.add_argument('--'+flag,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.set_defaults(action=evaluate)
    args=parser.parse_args()
    args.action(args)


if __name__=='__main__':
    main()
