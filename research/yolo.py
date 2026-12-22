"""Один QR-код на изображение. Используем самую уверенную рамку QRDet-N."""
from pathlib import Path
import os, csv, hashlib
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_CONFIG_DIR']=str(Path.cwd()/'config')
os.environ['MPLCONFIGDIR']=str(Path.cwd()/'mpl')
import numpy as np
import torch
from torch import nn
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.nn.modules import Conv,C2f,Bottleneck,SPPF,Concat,Segment,DFL,Proto,Detect
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import v8SegmentationLoss,BboxLoss
from ultralytics.utils.tal import TaskAlignedAssigner

def restrict_getattr(cls,attr):
    if cls is Detect and attr=='forward':
        return Detect.forward
    raise ValueError((cls,attr))
path=Path('qrdet-n.pt')
if hashlib.sha256(path.read_bytes()).hexdigest()!='ebf5af3f16b4b474450dadf946bc700be4a2a4f650e937597b1b0bc993772e3b':
    raise ValueError('Требуются веса QRDet-N v2.0_release')
allowed=[SegmentationModel,nn.Sequential,Conv,nn.Conv2d,nn.BatchNorm2d,nn.SiLU,C2f,nn.ModuleList,
    Bottleneck,SPPF,nn.MaxPool2d,nn.Upsample,Concat,Segment,DFL,Proto,nn.ConvTranspose2d,Detect,
    IterableSimpleNamespace,v8SegmentationLoss,nn.BCEWithLogitsLoss,TaskAlignedAssigner,BboxLoss,
    (restrict_getattr,'builtins.getattr')]
torch.set_num_threads(4)
with torch.serialization.safe_globals(allowed):
    checkpoint=torch.load(path,weights_only=True,map_location='cpu')
model=checkpoint['model'].float().eval()
assert model.model[-1].nc==1
print(model.names,flush=True)
import sys
rotated='--holdout' in sys.argv or '--angle' in sys.argv or '--label' in sys.argv
folder=Path('holdout' if '--holdout' in sys.argv else 'label' if '--label' in sys.argv else 'angle' if rotated else '.')
images=np.load(folder/'scenes.npz')['image']
with torch.inference_mode(),open(folder/'boxes.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow('row left top right bottom score'.split())
    for j in range(0,len(images),16):
        if not rotated: batch=1-np.unpackbits(images[j:j+16],axis=2)
        if rotated:
            batch=images[j:j+16].astype(np.float32)/255
        tensor=torch.from_numpy(batch).float()[:,None].repeat(1,3,1,1)
        raw=model(tensor)[0][0]
        assert raw.ndim==3 and raw.shape[1]==37
        for k,pred in enumerate(raw.numpy()):
            a,b,w,h,score=pred[:5,pred[4].argmax()].tolist()
            out.writerow([j+k,max(0,a-w/2),max(0,b-h/2),min(tensor.shape[-1],a+w/2),min(tensor.shape[-1],b+h/2),score])
        if j%320==0: f.flush()
