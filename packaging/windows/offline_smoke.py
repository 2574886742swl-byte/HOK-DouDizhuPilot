from pathlib import Path
import os,sys,importlib.machinery,importlib.util,subprocess,tkinter as tk
import numpy as np,torch
root=Path(__file__).resolve().parents[1];app=root/'app'
assert Path(sys.base_prefix).resolve()==(root/'runtime/cpu').resolve()
sys.path.insert(0,str(app/'core'))
import hok_ddz_auto as h
assert not torch.cuda.is_available()
eng=h.DouZeroWPEngine(str(app/'models'),adp_mode=False)
assert eng.available and len(eng.models)==3 and len(eng.resnet_models)==3 and str(eng.device)=='cpu'
with torch.no_grad():
 w=eng.models['landlord'](torch.zeros((1,5,162)),torch.zeros((1,373)))
 r=eng.resnet_models['landlord'](torch.zeros((1,40,54)),torch.zeros((1,15)))
 assert torch.isfinite(w).all() and torch.isfinite(r).all()
print('WP+ResNet 3+3 real weights; valid CPU outputs',flush=True)
assert eng.bid_sl_ort is not None or eng.bid_sl_cv2 is not None,'call-bid ONNX unavailable'
if eng.bid_sl_cv2 is not None:
 eng.bid_sl_cv2.setInput(np.zeros((1,60),dtype=np.float32));v=eng.bid_sl_cv2.forward();assert np.isfinite(v).all()
else:
 v=eng.bid_sl_ort.run(None,{'x':np.zeros((1,60),dtype=np.float32)});assert np.isfinite(v[0]).all()
print('Bid model inference OK',flush=True)
rec=h.ScreenRecognizer(templates_dir=str(app/'templates'),yolo_model_path=str(app/'models/yolo/ddz_yolo.pt'))
assert rec.yolo_model is not None
out=rec._yolo_detect_all(np.zeros((576,1280,3),dtype=np.uint8));assert isinstance(out,list)
print('Actual YOLO model synthetic frame inference OK',len(out),flush=True)
loader=importlib.machinery.SourceFileLoader('pilot_gui_smoke',str(app/'hok_ddz_gui.pyw'))
spec=importlib.util.spec_from_loader(loader.name,loader);m=importlib.util.module_from_spec(spec);sys.modules[loader.name]=m;loader.exec_module(m)
assert m.APP_VERSION=='v65.32'
gui=tk.Tk();gui.withdraw()
try:
 obj=m.DDZLauncherApp(gui);gui.update_idletasks();assert Path(obj._python_exe()).resolve()==Path(sys.executable).resolve()
 assert not obj.var_web_enabled.get() and obj.proc is None
 for k in [obj.var_templates,obj.var_models,obj.var_yolo_dir]:
  assert Path(k.get()).is_relative_to(app)
 obj._io_pool.shutdown(wait=False,cancel_futures=True);obj._push_pool.shutdown(wait=False,cancel_futures=True)
finally:gui.destroy()
print('Real Tkinter controller initialized without launching game or network services',flush=True)
for f in [app/'core/hok_ddz_auto.py',app/'core/train_yolo_ddz.py',app/'tools/bench_ensemble.py']:
 p=subprocess.run([sys.executable,'-B',f,'--help'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,cwd=app,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
 assert p.returncode==0,f.name
print('Worker CLI entrypoints 3/3',flush=True)
