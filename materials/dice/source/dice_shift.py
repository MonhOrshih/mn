from pathlib import Path
from collections import Counter
import csv, hashlib, json, re, unicodedata, statistics
O=Path('outputs/Dice_MN60k_MonTree_PAWS')
D=Path.home()/'Documents/Codex/2026-11-20/google-drive-plugin-google-drive-openai-2/work/major_revision/archive/datasets/original_report'
log={}
def load(p):
 log[p.name+'_'+p.parent.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 return [json.loads(r) for r in p.read_bytes().splitlines() if r.strip()]
def dump(n,data):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
def norm(s):return re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold())
def measure(r):
 a,b=(norm(r[f]) for f in ('text1','text2'))
 common=sum((Counter(a)&Counter(b)).values())
 n=len(a)+len(b);return (a==b,2*common/n,common,n,n-2*common)
def at(r):return r['text1'],r['text2'],r['label']
def summarize(k,d):
 v=[measure(r) for r in d]
 valid=[sc for eq,sc,*_ in v if not eq]
 high=sum(sc>=.80 for sc in valid)
 return dict(split=k,N=len(v),identical=len(v)-len(valid),used=len(valid),high=high,pct=100*high/len(valid),mean_dice=statistics.mean(valid),incl_identical_pct=100*(len(v)-len(valid)+high)/len(v))
summ=[];matched=[];details=[]
for tag,split,p in [('dev','validation','work/montree-2141/validation/paws.jsonl'),('test','test','work/paws-mn-corrected/paws-test.jsonl')]:
 def arc(kind):
  rows=[x for x in load(D/kind/f'combined_{split}.jsonl') if x['source']=='paws' and x['original_split']==split]
  a={int(x['source_id'])+1:x for x in rows};assert len(a)==len(rows);return a
 def current(p):
  lst=load(Path(p));a={int(x['id'].split(':')[-1]):x for x in lst};assert len(a)==len(lst);return a
 old=arc('data_mn_original');eng=arc('data_en')
 en=current('work/paws-en-official/data/'+tag+'.jsonl');new=current(p)
 assert len(en)==8000 and all(en[i]['label']==new[i]['label'] for i in new)
 same=sorted(old.keys()&new.keys())
 assert all(at(eng[i])==at(en[i]) and old[i]['label']==en[i]['label'] for i in same)
 if tag=='dev':assert len(same)==7149 and all(at(old[i])==at(new[i]) for i in same)
 summ.extend([summarize('EN_'+tag,en.values()),summarize('MN_'+tag,new.values()),summarize('EN_ids_of_MN_'+tag,[en[i] for i in new])])
 if tag=='test':
  assert len(same)==7195
  summ.append(summarize('archive_test_7195',[old[i] for i in same]))
  summ.append(summarize('revised_test_7195',[new[i] for i in same]))
  for i in same:
   (e1,x,m,n,u),(e2,y,j,k,v)=measure(old[i]),measure(new[i])
   details.append(dict(id=i,label=new[i]['label'],archive_identical=int(e1),new_identical=int(e2),kept=int(not e1 and not e2),archive_dice=x,revised_dice=y,old_high=int(x>=.80),new_high=int(y>=.80),old_common=m,new_common=j,old_tokens=n,new_tokens=k,old_unshared=u,new_unshared=v))
  use=[r for r in details if r['kept']]
  assert len(use)==6863
  for lbl in [0,1,'all']:
   sub=[r for r in use if lbl=='all' or r['label']==lbl]
   table=Counter((r['old_high'],r['new_high']) for r in sub)
   lo,up,down,hi=[table[k] for k in [(0,0),(0,1),(1,0),(1,1)]]
   matched.append(dict(label=lbl,N=len(sub),archive_high=hi+down,revised_high=hi+up,old_pct=(hi+down)*100/len(sub),new_pct=(hi+up)*100/len(sub),gap_pp=100*(up-down)/len(sub),low_low=lo,low_high=up,high_low=down,high_high=hi,**{k:statistics.mean(r[k] for r in sub) for k in ('old_common','new_common','old_tokens','new_tokens','old_unshared','new_unshared','archive_dice','revised_dice')}))
  print('excluded',Counter((r['archive_identical'],r['new_identical']) for r in details))
  print('crossing despite no latin',[sum(int(r[key]) for r in use if not re.search('[a-zA-Z]', ''.join(at(old[r['id']])[:2]+at(new[r['id']])[:2]))) for key in ('old_high','new_high')])
  for c,dct in [('archive',old),('revised',new)]:
   sub=[dct[r['id']] for r in use];summ.append(summarize('matched_'+c,sub))
   print(c,sum(measure(r)[1]==1 for r in sub))
  (O/'example_578.json').write_text(json.dumps(dict(english=at(en[578]),archive=at(old[578]),revised=at(new[578])),ensure_ascii=False,indent=2),encoding='utf-8')
print(summ);print(matched)
dump('paws_distributions.csv',summ);dump('paws_matched.csv',matched);dump('paws_per_pair.csv',details)
(O/'paws_source_hashes.json').write_text(json.dumps(log,indent=2))
