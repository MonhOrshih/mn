"""Check the published split files, given the repository root. Python 3.11+."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parents[2]
specs = json.loads(Path(__file__).with_name('release_splits.json').read_text('utf-8'))
for split, rec in specs.items():
    p = root / rec['file']
    with p.open('rb') as inp:
        if hashlib.file_digest(inp, 'sha256').hexdigest() != rec['file_sha256']:
            raise ValueError(f'File changed: {split}')
    with (gzip.open(p, 'rt', encoding='utf-8-sig') if p.suffix=='.gz' else p.open(encoding='utf-8-sig', newline='')) as inp:
        it = map(json.loads, inp) if p.suffix=='.gz' else csv.DictReader(inp)
        labels = [int(row['label']) for row in it]
    if (len(labels),labels.count(0),labels.count(1)) != (rec['rows'],rec['negative'],rec['positive']):
        raise ValueError(f'Label counts changed: {split}')
    print(split, len(labels), 'OK')
