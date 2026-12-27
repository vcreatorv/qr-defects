"""Один QR-код на изображение. Используем самую уверенную рамку QRDet-N."""
from pathlib import Path
import os, csv, hashlib
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_CONFIG_DIR']=str(Path.cwd().parent/'config')
os.environ['MPLCONFIGDIR']=str(Path.cwd().parent/'mpl')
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
path=Path(os.environ['QR_WEIGHTS'])
if hashlib.sha256(path.read_bytes()).hexdigest()!='ebf5af3f16b4b474450dadf946bc700be4a2a4f650e937597b1b0bc993772e3b':
    raise ValueError('Требуются веса QRDet-N v2.0_release')
allowed=[SegmentationModel,nn.Sequential,Conv,nn.Conv2d,nn.BatchNorm2d,nn.SiLU,C2f,nn.ModuleList,
    Bottleneck,SPPF,nn.MaxPool2d,nn.Upsample,Concat,Segment,DFL,Proto,nn.ConvTranspose2d,Detect,
    IterableSimpleNamespace,v8SegmentationLoss,nn.BCEWithLogitsLoss,TaskAlignedAssigner,BboxLoss,
    (restrict_getattr,'builtins.getattr')]
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
with torch.serialization.safe_globals(allowed):
    checkpoint=torch.load(path,weights_only=True,map_location='cpu')
model=checkpoint['model'].float().eval()
assert model.model[-1].nc==1
