from pathlib import Path
import json
from tokenizers import Tokenizer
import argparse
cli=argparse.ArgumentParser(description="Check original tokenizers without loading model weights")
for name in ('mbert','xlmr','gemma2'):
 cli.add_argument(name,type=Path,help=f"{name} tokenizer.json")
paths=vars(cli.parse_args())
A='Бат Доржийг дуудлаа.'
B='Дорж Батыг дуудлаа.'
P='task: sentence similarity | query: '
choices={'mbert':'paws_mn60k','xlmr':'paws_montree_mn60k','gemma2':'paws_mn60k'}
out={'sentence_A':A,'sentence_B':B,'prompt_for_gemma2':P,'models':{}}
for model,ds in choices.items():
 p=paths[model]
 t=Tokenizer.from_file(str(p));t.no_truncation();t.no_padding()
 ea=t.encode(A,add_special_tokens=False);eb=t.encode(B,add_special_tokens=False)
 row={'A':{'tokens':ea.tokens,'ids':ea.ids,'count_without_special':len(ea.ids)},'B':{'tokens':eb.tokens,'ids':eb.ids,'count_without_special':len(eb.ids)}}
 if model!='gemma2':
  e=t.encode(A,B,add_special_tokens=True)
  row['joint_pair']={'tokens':e.tokens,'ids':e.ids,'type_ids':e.type_ids,'count_with_special':len(e.ids),'special_token_count':sum(e.special_tokens_mask)}
 else:
  for key,s in [('prompted_A',A),('prompted_B',B)]:
   e=t.encode(P+s,add_special_tokens=True)
   row[key]={'tokens':e.tokens,'ids':e.ids,'count_with_special':len(e.ids),'special_token_count':sum(e.special_tokens_mask)}
 out['models'][model]=row
expected=json.loads(Path(__file__).with_name('tokenization_examples.json').read_text('utf-8'))
if out!=expected:
 raise ValueError("Tokenizer encodings differ from saved examples")
print("Verified 3 tokenizers")
