from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
import cv2 as cv
from decode import box_iou
def read(file):
    with open(file) as f:return list(csv.DictReader(f))
scenes=np.load('scenes.npz')['image']
d,base,boxes=map(read,('design.csv','decoded.csv','boxes.csv'))
assert len(scenes)==len(d)==len(base)==len(boxes)==4200
assert len(set(i['text'] for i in d))==100
assert len(set((i['text'],i['version'],i['defect'],i['zone']) for i in d))==4200
reader=cv.QRCodeDetector()
fields='cv_box yolo_box cv exact_corners yolo_decode wechat zxing fallback cv_yolo'.split()
groups=defaultdict(list)
with open('results.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow([*d[0],*fields,'iou_cv','iou_yolo','confidence','wrong_yolo'])
    for j,(p,q,b) in enumerate(zip(d,base,boxes)):
        assert j==int(q['row'])==int(b['row'])
        x,y,s=[int(p[a]) for a in ('x','y','size')]
        text=p['text']
        l,t,r,u,score=[float(b[z]) for z in ('left','top','right','bottom','score')]
        iou=box_iou((l,t,r,u),x,y,s)
        cvhit=int(float(q['iou_cv'])>=.5)
        yhit=int(score>=.5 and iou>=.5)
        ys=''
        if score>=.5:
            im=255*(1-np.unpackbits(scenes[j],axis=1))
            quad=np.array([[[l,t],[r-1,t],[r-1,u-1],[l,u-1]]],np.float32)
            try:ys=reader.decode(im,quad)[0]
            except UnicodeDecodeError:ys='!invalid!'
        back=int(q['cv']) if int(q['wrong_cv']) or int(q['cv']) else int(ys==text)
        data=[cvhit,yhit,int(q['cv']),int(q['exact_corners']),int(ys==text),int(q['wechat']),int(q['zxing']),int(q['fallback']),back]
        writer.writerow([*p.values(),*data,q['iou_cv'],round(iou,6),round(score,6),int(bool(ys) and ys!=text)])
        name=p['defect']+'_'+p['zone']
        for key in ['total',name,'v'+p['version']+'_'+name,'group_'+p['defect']]:
            groups[key].append(data)
with open('summary.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['key','n',*fields])
    for key,x in groups.items():
        out=[key,len(x),*np.sum(x,axis=0)]
        writer.writerow(out)
        if not key.startswith('v') or 'stripe' in key:print(*out)
print('errors',[(k,sum(int(row[k]) for row in base)) for k in ('wrong_cv','wrong_wechat','wrong_zx')])
