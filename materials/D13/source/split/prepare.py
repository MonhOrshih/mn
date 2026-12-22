"""Reconstruct the aligned split from pinned baseline files, preserving IDs and labels.

Run from the repository: python -B work/montree_grouped_5/split/prepare.py
The three seed runs for both encoders always consume this same training file.
"""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

OUT = Path(__file__).resolve().parent
WORK = OUT.parent.parent
OLD = WORK / 'montree-50k'
GEN = OLD / 'split_data.py'
MIX = 'paws_montree_mn60k'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(value, expected, name):
    if value != expected:
        raise ValueError(f'{name}: expected {expected}, found {value}')


def serial(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n',
                    encoding='utf-8', newline='\n')


def main():
    check(sha(GEN), '4715ec89673556559c884c995069b252b719285e6fce1966e23ca35be2f594e6', 'partition code')
    spec = importlib.util.spec_from_file_location('native_split', GEN)
    split = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split)
    source = OLD / 'source'
    inputs = {
        'csv': (split.CSV_FILE, 'a9122c5dc924613b64337d2d9712db463e91df39f51db138fdccea1d303cfba3'),
        'baseline_montree_train': (OLD / 'split/train.jsonl', '3b840137eba579b1a915867a5f5cc990337a16fdc12019d0585eb8cf7e9c9041'),
        'baseline_montree_test': (OLD / 'split/test.jsonl', '242d0eca7274e63e574178b0c6a433600e2d0aa2ec48394aead1264a8f2dc451'),
        'baseline_mix': (source / f'{MIX}.jsonl', '8d26332c7c518e0a31d9817e69103f34d4b4eaf19b9769a00313ac3de7460ccb'),
        'mn60k_train': (split.MN / 'train.jsonl', '73822d673df1d9fd9f6d034f61f626221706c181a23da66bd789235998664fe8'),
        'mn60k_test': (split.MN / 'test.jsonl', 'e526512d6b4085f677d2920f9d14fb0c7d0130aa006156479a0396f0d9faaac9'),
        'paws_train': (split.PAWS['train'], 'b34e7d0f5dd527cfee39291720209b11f746c192281b2214af0899c0a067dea5'),
        'paws_test': (split.PAWS['test'], 'fc7f0c21866eb3e358d6bfaa48ca7d33e4a139071b90b9b79378a7399d16906d'),
        'paws_dev': (split.PAWS['validation'], '2aad0eb3fdea130a2b8b2de3cc01dced84e245c13520ac2649308ffa1b958ad6'),
    }
    for name, (path, pin) in inputs.items():
        check(sha(path), pin, name)
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        split.HERE = Path(temp)
        stage = split.HERE / 'split'
        manifest = split.prepare('aligned')
        check([manifest['splits'][s]['pairs'] for s in ('train','test')], [45083,4917], 'MonTree sizes')
        # Native generator reconstructs components from the CSV and original MN60k group IDs.
        # Compare every generated record against the baseline using the original serialized lines.
        before = collections.Counter(line for s in ('train','test')
                                     for line in inputs['baseline_montree_'+s][0].read_bytes().splitlines())
        after = collections.Counter(line for s in ('train','test')
                                    for line in (stage / f'{s}.jsonl').read_bytes().splitlines())
        if before != after:
            raise ValueError('One or more source rows changed in regrouping.')
        del before, after
        parts = {'paws':split.PAWS['train'], 'montree':stage / 'train.jsonl', 'mn60k':split.MN / 'train.jsonl'}
        combined = stage / f'{MIX}.jsonl'
        with combined.open('wb') as out:
            for path in parts.values():
                with path.open('rb') as f:
                    shutil.copyfileobj(f, out)
        labels = collections.Counter()
        counts = collections.Counter()
        ids = set()
        with combined.open('rb') as f:
            for line in f:
                row = json.loads(line)
                ids.add(row['id'])
                labels[row['label']] += 1
                counts[row['source']] += 1
        check(len(ids), 139026, 'unique training IDs')
        check(dict(counts), {'paws':39943, 'montree':45083, 'mn60k':54000}, 'training counts')
        check(set(labels), {0,1}, 'class labels')
        receipt = dict(dataset=MIX, rows=len(ids), source_counts=dict(counts),
                       labels_0_1=[labels[0],labels[1]], parts={s:sha(p) for s,p in parts.items()},
                       data_sha256=sha(combined))
        serial(stage / f'{MIX}_receipt.json', receipt)
        manifest['merged_train'] = receipt
        manifest['input_pins'] = {k:v for k,(_,v) in inputs.items()}
        manifest['unchanged_montree_rows'] = 50000
        manifest['combined_test_rows'] = 8000 + 4917 + 6000
        serial(stage / 'manifest.json', manifest)
        for p in stage.iterdir():
            dest = OUT / p.name
            if dest.exists() and sha(dest) != sha(p):
                raise ValueError(f'Existing output changed: {dest}')
        for p in sorted(stage.iterdir(), key=lambda x:x.name=='manifest.json'):
            if not (OUT / p.name).exists():
                p.replace(OUT / p.name)
        print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
