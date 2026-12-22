from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,urllib.request,hashlib,shutil,time
root=Path(__file__).resolve().parent
def getfile(args):
 key,repo,rev,x=args
 n=x['rfilename']
 target=root/key/n
 target.parent.mkdir(exist_ok=True,parents=True)
 tmp=target.with_suffix('.tmp.'+target.suffix)
 for i in range(3):
  try:
   if not target.is_file():
    url='https://huggingface.co/'+repo+'/resolve/'+rev+'/'+n+('?download=true' if i==1 else '')
    with urllib.request.urlopen(url,timeout=45) as r,tmp.open('wb') as f:
     shutil.copyfileobj(r,f,1024*256)
    assert tmp.stat().st_size==x['size'],(n,tmp.stat().st_size,x['size'])
    if x.get('lfs'):
     with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==x['lfs']['sha256']
    else:
     assert hashlib.sha1(('blob '+str(x['size'])+'\0').encode()+tmp.read_bytes()).hexdigest()==x['blobId']
    tmp.replace(target)
   print(key,n,target.stat().st_size,flush=True)
   return
  except Exception as e:
   print(key,n,repr(e)[:145],flush=True)
   time.sleep(1)
 raise RuntimeError(n)
tasks=[]
for key,repo in [('mini','gmunkhtur/paraphrase-mongolian-minilm-mn_v2'),('bert','tugstugi/bert-base-mongolian-cased')]:
 a=json.loads((root/(repo.split('/')[-1]+'.json')).read_text())
 assert a['id']==repo
 for x in a['siblings']:
  if x['rfilename'] in ['pytorch_model.bin','spiece.model','model.safetensors','README.md'] or x['rfilename'].endswith('.json') and x['rfilename']!='unigram.json':
   tasks.append((key,repo,a['sha'],x))
with ThreadPoolExecutor(6) as ex:list(ex.map(getfile,sorted(tasks,key=lambda t:-t[3]['size'])))
