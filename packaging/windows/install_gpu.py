"""Optional GPU runtime provisioning. Run only after explicit launcher consent."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys,time,uuid
import requests
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'runtime'
GPU=RUNTIME/'gpu'
CACHE=ROOT/'support'/'wheel-cache'
FILES=[
('torch-2.14.1+cu126-cp315-cp315-win_amd64.whl','https://download-r2.pytorch.org/whl/cu126/torch-2.14.1%2Bcu126-cp315-cp315-win_amd64.whl','e6e82966ed173fbf9535f2e7e6a572e91b29e583667decd242c7c93e8de96ad8',2623170823),
('torchvision-0.29.1+cu126-cp315-cp315-win_amd64.whl','https://download-r2.pytorch.org/whl/cu126/torchvision-0.29.1%2Bcu126-cp315-cp315-win_amd64.whl','bf405f8717c6bf8a255cd7b603b5f17d6b35c750718837e73acae5e194bb7179',6080700)
]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def wheel(row):
 name,url,sha,n=row
 dst=CACHE/name;part=CACHE/(name+'.part')
 if dst.is_file():
  if dst.stat().st_size==n and digest(dst)==sha:return dst
  raise RuntimeError('Existing verified wheel filename has unexpected size/hash: '+name)
 for attempt in range(6):
  offset=part.stat().st_size if part.exists() else 0
  if offset==n:break
  if offset>n:raise RuntimeError('Unexpected oversized partial file')
  try:
   with requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(30,90)) as res:
    res.raise_for_status()
    # Only resume if server acknowledges exact requested offset.
    if offset and (res.status_code!=206 or not res.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
     offset=0
    with part.open('ab' if offset else 'wb') as out:
     last=offset
     for chunk in res.iter_content(1024*1024):
      if not chunk:continue
      out.write(chunk);offset+=len(chunk)
      if offset-last>=64*1024*1024:
       print(f'{name}: {offset/1024**2:.0f}/{n/1024**2:.0f} MiB',flush=True);last=offset
    if offset==n:break
  except requests.RequestException as exc:
   print('Network interrupted; resuming verified URL:',type(exc).__name__,flush=True);time.sleep(3)
 if part.stat().st_size!=n or digest(part)!=sha:raise RuntimeError('Download integrity check failed: '+name)
 os.replace(part,dst)
 return dst
def child(rt,cmd):
 env=os.environ.copy();env['PYTHONHOME']=str(rt);env['PYTHONNOUSERSITE']='1';env.pop('PYTHONPATH',None)
 env['HOK_COMPUTE_MODE']='gpu';env.pop('CUDA_VISIBLE_DEVICES',None)
 subprocess.run([str(rt/'python.exe'),'-B',*map(str,cmd)],check=True,env=env,cwd=ROOT)
def main():
 if '--confirmed' not in sys.argv:raise RuntimeError('Open the launcher and confirm this optional installation first.')
 if GPU.exists():raise RuntimeError('GPU runtime already exists; not overwriting it.')
 if shutil.disk_usage(ROOT).free<12*1024**3:raise RuntimeError('GPU installation requires at least 12 GiB free space.')
 CACHE.mkdir(parents=True,exist_ok=True)
 lock=ROOT/'support/gpu-install.lock'
 with lock.open('x') as marker:marker.write(str(os.getpid()))
 try:
  wheels=[wheel(x) for x in FILES]
  candidate=RUNTIME/('.gpu-install-'+uuid.uuid4().hex[:8])
  shutil.copytree(RUNTIME/'cpu',candidate,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
  child(candidate,['-m','pip','--isolated','uninstall','-y','torch','torchvision'])
  child(candidate,['-m','pip','--isolated','install','--no-index','--no-deps',*wheels])
  child(candidate,['-m','pip','--isolated','check'])
  child(candidate,[ROOT/'support'/'probe_runtime.py','gpu'])
  if GPU.exists():raise RuntimeError('GPU runtime appeared concurrently; not replacing it')
  candidate.rename(GPU)
  print('GPU runtime installed and verified. Reopen the launcher and choose GPU or Auto.',flush=True)
 finally:
  lock.unlink(missing_ok=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  print('GPU installation stopped:',exc,flush=True)
  if '--interactive' in sys.argv:input('Press Enter to close...')
  raise SystemExit(1)
 if '--interactive' in sys.argv:input('Press Enter to close...')
