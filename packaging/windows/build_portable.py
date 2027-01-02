from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, urllib.request
from urllib.parse import unquote,urlsplit
HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description='Build Windows CPU portable edition')
ap.add_argument('--python-base',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--cache',type=Path,required=True)
ap.add_argument('--csc',type=Path,default=Path(os.environ.get('WINDIR',r'C:\Windows'))/'Microsoft.NET/Framework64/v4.0.30319/csc.exe')
a=ap.parse_args();repo=HERE.parents[1];base=a.python_base.resolve();out=a.output.resolve();cache=a.cache.resolve()
if out.exists():raise SystemExit('Output already exists; no overwrite.')
assert subprocess.check_output([str(base/'python.exe'),'-I','-c','import sys,struct; print(sys.version.split()[0],struct.calcsize("P")*8)'],text=True).strip()=='3.15.2 64'
out.mkdir(parents=True);cache.mkdir(parents=True,exist_ok=True)
app=out/'app';rt=out/'runtime/cpu';support=out/'support';rt.mkdir(parents=True);support.mkdir()
def copy(src,dst):dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
files=[repo/'hok_ddz_gui.pyw',*list((repo/'core').glob('*.py')),*list((repo/'tools').glob('*.py'))]
for n,ext in [('models',{'.pt','.ckpt','.onnx','.json'}),('templates',{'.png','.npz'}),('data',{'.npz'}),('yolo_dataset/labels',{'.txt'})]:
 files.extend(p for p in (repo/n).rglob('*') if p.is_file() and p.suffix.lower() in ext)
files.extend(repo/n for n in ('yolo_dataset/classes.txt','yolo_dataset/data.yaml'))
for f in files:copy(f,app/f.relative_to(repo))
for f in ('python.exe','pythonw.exe','python3.dll','python315.dll','python3t.dll','LICENSE.txt'):
 if (base/f).is_file():copy(base/f,rt/f)
shutil.copytree(base/'DLLs',rt/'DLLs',ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pdb'))
shutil.copytree(base/'Lib',rt/'Lib',ignore=shutil.ignore_patterns('site-packages','__pycache__','*.pyc','test','tests'))
(rt/'Lib/site-packages').mkdir()
env={**os.environ,'PYTHONHOME':str(rt),'PYTHONNOUSERSITE':'1','PYTHONPATH':''}
def pip(*args):subprocess.run([str(rt/'python.exe'),'-B','-m','pip','--isolated','--disable-pip-version-check',*map(str,args)],check=True,env=env)
subprocess.run([str(rt/'python.exe'),'-B','-m','ensurepip','--upgrade'],check=True,env=env)
lock=json.loads((HERE/'requirements-lock.json').read_text('utf-8'))
def download(item):
 u=item['url'];name=unquote(urlsplit(u).path.split('/')[-1]);p=cache/name
 if not p.exists():
  tmp=cache/(name+'.part')
  with urllib.request.urlopen(u,timeout=90) as resp,tmp.open('wb') as f:shutil.copyfileobj(resp,f,length=1024*1024)
  if sha(tmp)!=item['sha256']:raise RuntimeError('Hash mismatch: '+name)
  os.replace(tmp,p)
 if sha(p)!=item['sha256']:raise RuntimeError('Hash mismatch: '+name)
 return p
wheels=[];sd=[]
for item in lock:
 p=download(item);(sd if item.get('kind')=='sdist' else wheels).append(p)
pip('install','--no-index','--no-deps',*wheels)
for p in sd:pip('install','--no-index','--no-deps','--no-build-isolation',p)
pip('check')
for n in json.loads((HERE/'excluded-binaries.json').read_text('utf-8')):
 p=(rt/n).resolve();assert rt.resolve() in p.parents
 if p.is_file():p.unlink()
for p in list(rt.rglob('*.pyc'))+list(rt.rglob('*.pyo'))+list(rt.rglob('direct_url.json')): 
 if p.is_file():p.unlink()
if (rt/'Scripts').is_dir():shutil.rmtree(rt/'Scripts')
for n in ('NativeLauncher.cs','install_gpu.py','probe_runtime.py','offline_smoke.py','requirements-lock.json','excluded-binaries.json','build_portable.py','README.md','RUNTIME_NOTICES.md','CPython-3.15.2-license.rst'):
 copy(HERE/n,support/n)
for n in ('LICENSE','MODEL_SOURCES.md','THIRD_PARTY_NOTICES.md'):copy(repo/n,support/n)
shutil.copytree(repo/'LICENSES',support/'LICENSES')
subprocess.run([str(a.csc),'/nologo','/target:winexe','/platform:x64','/reference:System.Windows.Forms.dll','/reference:System.Drawing.dll','/out:'+str(out/'HOK-DouDizhuPilot.exe'),str(support/'NativeLauncher.cs')],check=True)
copy(HERE/'USER_GUIDE.md',out/'使用说明.md')
print('Portable folder:',out)
