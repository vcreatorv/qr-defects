import numpy as np, csv
from pathlib import Path
from collections import defaultdict
def table(path):
    with open(path) as f:return list(csv.DictReader(f))
r=table('results.csv')
assert len(r)==4200 and len(set(t['text'] for t in r))==100
assert all(q['yolo_decode']==q['exact_corners'] for q in r)
print('wrong_yolo',sum(int(q['wrong_yolo']) for q in r))
print('conf/min iou',min(float(q['confidence']) for q in r),min(float(q['iou_yolo']) for q in r))
print('cases when cv succeeds but iou<.5',sum(q['cv']=='1' and q['cv_box']=='0' for q in r))
print('paired',sum(q['cv']=='0' and q['yolo_decode']=='1' for q in r),sum(q['cv']=='1' and q['yolo_decode']=='0' for q in r))
idx=np.random.default_rng(20261222).integers(0,100,(10000,100))
def dif(q,a,b):
    y=defaultdict(list)
    for t in q:y[int(t['id'])].append(int(t[a])-int(t[b]))
    vals=np.array([np.mean(y[i]) for i in range(100)])*100
    return np.round([vals.mean(),*np.percentile(vals[idx].mean(axis=1),[2.5,97.5])],3)
print(dif(r,'yolo_decode','cv'))
print(dif(r,'yolo_box','cv_box'))
for loc in ['TL','TR','BL','BR','C']:
 z=[q for q in r if q['zone']==loc]
 print(loc,*[sum(int(q[metric]) for q in z) for metric in ['cv_box','yolo_box','cv','yolo_decode','wechat','zxing']])
for s in ('clean','white','black','stripe'):
 z=[q for q in r if q['defect']==s]
 print(s, dif(z,'yolo_decode','cv'))
print('saved template controls')
