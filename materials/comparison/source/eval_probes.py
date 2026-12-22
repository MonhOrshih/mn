"""Run from the project root with the archived inputs in outputs/Baselines_18917/run.json.
Checkpoints must be downloaded into work/comparative_3/{bert,mini}. No remote code."""
import json, csv, sys, hashlib, platform, time, re, unicodedata as ud, gc
from pathlib import Path
import torch, sentencepiece as sp, tokenizers, transformers, numpy as np
import torch.nn.functional as F
from transformers import BertModel, BertConfig
from safetensors.torch import load_file
import safetensors
root=Path('work/comparative_3')
out=Path('outputs/Comparison_prior_3')
out.mkdir(parents=True,exist_ok=True)
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,data):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def get_threshold(v,y):
 x,ix=np.unique(v,return_inverse=True)
 a=np.bincount(ix,weights=y);b=np.bincount(ix,weights=1-y)
 hits=np.r_[0,b.cumsum()]+np.r_[a[::-1].cumsum()[::-1],0]
 thresh=float(np.r_[x,np.nextafter(x[-1],np.inf)][np.flatnonzero(hits==hits.max())[-1]])
 assert int(((v>=thresh)==y).sum())==int(max(hits))
 return thresh
def scores(model,k,y,p):
 tn,fp,fn,tp=np.bincount(2*y+p,minlength=4).tolist()
 n=len(y)
 return dict(model=model,split=k,n=n,correct=tn+tp,TN=tn,FP=fp,FN=fn,TP=tp,ACC=100*(tn+tp)/n,balanced_ACC=50*(tn/(tn+fp)+tp/(tp+fn)),macro_F1=100*(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)))
meta=json.loads(Path('outputs/Baselines_18917/run.json').read_bytes())
rows=[]
for tag in ('dev','paws','mn60k','montree'):
 p=Path(meta['input_paths'][tag]);assert digest(p)==meta['input_hashes'][tag]
 for l in p.read_bytes().splitlines():
  r=json.loads(l)
  h=hashlib.sha256(json.dumps([r['text1'],r['text2']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
  rows.append(dict(split=tag,id=r['id'],label=r['label'],pair_sha256=h,a=r['text1'].strip(),b=r['text2'].strip()))
groups=np.array([r['split'] for r in rows]);y=np.array([r['label'] for r in rows])
dev=groups=='dev';test=~dev
assert len(rows)==26066 and sum(test)==18917 and sum(dev)==7149
docs=list(dict.fromkeys(t for r in rows for t in (r['a'],r['b'])))
lookup={s:i for i,s in enumerate(docs)}
pairs=np.array([[lookup[r['a']],lookup[r['b']]] for r in rows])
pred=[{k:v for k,v in r.items() if k not in ['a','b']} for r in rows]
outputs=[]
torch.set_num_threads(4)
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
device='cuda' if torch.cuda.is_available() else 'cpu'
log=dict(torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,sentencepiece=sp.__version__,tokenizers=tokenizers.__version__,safetensors=safetensors.__version__,python=platform.python_version(),device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',inputs=meta['input_hashes'],paths=meta['input_paths'],models={},pooling='Mean of last hidden states incl. special tokens, excluding right padding. FP32 cosine, no training. All sequences used without truncation. Sort by length and encode batches of 96 unique texts.',selection='Highest threshold maximizing PAWS Dev accuracy, inclusive. Frozen before applying to held-out splits.',test='Original grouped MonTree with 71 negatives. Not the later all-positive variant.')
@torch.inference_mode()
def run(name,slug,rev):
 d=root/name
 config=BertConfig.from_json_file(str(d/'config.json'))
 config._attn_implementation='sdpa'
 model=BertModel(config,add_pooling_layer=False)
 if name=='bert':
  f=d/'pytorch_model.bin'
  state=torch.load(f,map_location='cpu',weights_only=True)
  state={k[5:]:v for k,v in state.items() if k.startswith(('bert.encoder.','bert.embeddings.')) and not k.endswith('position_ids')}
  tok=sp.SentencePieceProcessor(model_file=str(d/'spiece.model'))
  assert [tok.id_to_piece(i) for i in [3,4,5]]==['[PAD]','[CLS]','[SEP]']
  ids=[[4]+tok.encode(' '.join(x.split()).replace('``','"').replace("''",'"'))+[5] for x in docs]
  pad=3
 else:
  f=d/'model.safetensors'
  state={k:v for k,v in load_file(f).items() if not k.startswith('pooler.')}
  tok=tokenizers.Tokenizer.from_file(str(d/'tokenizer.json'))
  tok.no_padding();tok.no_truncation()
  ids=[x.ids for x in tok.encode_batch(docs)]
  pad=tok.token_to_id('<pad>')
  assert all(x[0]==0 and x[-1]==2 for x in ids)
 model.load_state_dict(state,strict=True);del state
 model.to(device).eval()
 lens=np.array(list(map(len,ids)))
 assert lens.max()<=config.max_position_embeddings and lens[pairs[test]].max()<=128
 ix=np.argsort(lens,kind='stable')
 print(name,'unique texts',len(docs),'lengths',lens.max(),lens[pairs[test]].max(),flush=True)
 emb=torch.empty((len(docs),config.hidden_size),device='cpu')
 for start in range(0,len(docs),96):
  which=ix[start:start+96]
  width=int(lens[which].max())
  k=torch.tensor([ids[i]+[pad]*(width-len(ids[i])) for i in which],device=device)
  mask=(torch.arange(width,device=device)[None,:]<torch.as_tensor(lens[which],device=device)[:,None]).long()
  h=model(input_ids=k,attention_mask=mask).last_hidden_state
  emb[which]=F.normalize((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True),dim=1).cpu()
  if start%9600==0:print(name,start,flush=True)
 def cosine(idx):
  left,right=pairs[idx].T
  return (emb[left]*emb[right]).sum(dim=-1).numpy().astype(np.float64).clip(-1,1)
 sim=np.zeros(len(rows))
 sim[dev]=cosine(dev)
 th=get_threshold(sim[dev],y[dev])
 sim[test]=cosine(test)
 assert np.isfinite(sim).all()
 p=(sim>=th).astype(int)
 for i in range(len(pred)):
  pred[i][name+'_cosine']=float(sim[i]);pred[i][name+'_pred']=int(p[i])
 for split in ['dev','paws','mn60k','montree','pooled']:
  select=test if split=='pooled' else groups==split
  g=scores(name,split,y[select],p[select]);outputs.append(g);print(g,flush=True)
 log['models'][name]=dict(repo=slug,revision=rev,sha256={str(p.relative_to(d)):digest(p) for p in d.rglob('*') if p.is_file()},threshold=th,dev_max=int(lens[pairs[dev]].max()),dev_gt128=int((lens[pairs[dev]]>128).sum()),test_max=int(lens[pairs[test]].max()),test_gt128=int((lens[pairs[test]]>128).sum()),truncated=0,embedding=config.hidden_size)
 print('threshold',th,flush=True)
for args in [('bert','tugstugi/bert-base-mongolian-cased','f07c2d5cb25c1fc6baac69a875e8e1bbd040872a'),('mini','gmunkhtur/paraphrase-mongolian-minilm-mn_v2','d942f566c5054b3c6e083ffcb492d209cc9a8ccd')]:
 run(*args);gc.collect();torch.cuda.empty_cache()
 write('metrics.csv',outputs);write('predictions.csv',pred)
 (out/'run.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
