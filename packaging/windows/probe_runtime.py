from pathlib import Path
import os,sys
import torch
import cv2
import numpy as np
mode=sys.argv[1] if len(sys.argv)>1 else 'cpu'
assert mode in ('cpu','gpu')
if mode=='gpu':
 if not torch.cuda.is_available():raise RuntimeError('CUDA driver/device is unavailable')
 device='cuda:0'
else:
 device='cpu'
 if torch.cuda.is_available():raise RuntimeError('CPU isolation failed')
x=torch.ones((2,2),device=device)
assert torch.equal((x@x).cpu(),torch.full((2,2),2.))
print('OK mode='+mode+' torch='+torch.__version__+' cuda='+str(torch.version.cuda)+' opencv='+cv2.__version__,flush=True)
