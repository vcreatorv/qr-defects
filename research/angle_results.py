import numpy as np
from decode import cv, box_iou
from collections import defaultdict
import csv
def read_rows(name):
    with open(name) as f:return list(csv.DictReader(f))
import sys
folder='label' if '--label' in sys.argv else 'angle'
main=read_rows('results.csv')
data=read_rows(f'{folder}/index.csv')
boxes=read_rows(f'{folder}/boxes.csv')
ims=np.load(f'{folder}/scenes.npz')['image']
assert len(ims)==len(boxes)==len(data)==800
groups=defaultdict(list)
a=cv.QRCodeDetector()
def decoded(im,quad,expected):
    try:return int(a.decode(im,np.array([quad],np.float32))[0]==expected)
    except (UnicodeDecodeError,cv.error):return 0
with open(f'{folder}/results.csv','w',newline='') as g:
    w=csv.writer(g)
    w.writerow('row id condition angle cv cv_box yolo_box yolo_decode exact_corners'.split())
    for i,(p,b,im) in enumerate(zip(data,boxes,ims)):
        assert int(b['row'])==i
        src=main[int(p['row'])]
        t=src['text']
        x,y,s,deg=[int(p[h]) for h in ('x','y','size','angle')]
        mat=cv.getRotationMatrix2D((x+(s-1)/2,y+(s-1)/2),deg,1)
        pts=np.array([[x,y],[x+s-1,y],[x+s-1,y+s-1],[x,y+s-1]],np.float32)
        gt=cv.transform(pts[None],mat)[0]
        ox,oy=gt.min(axis=0)
        side=gt[:,0].max()-ox+1
        l,m,r,d,score=[float(b[z]) for z in ('left','top','right','bottom','score')]
        hit=int(score>=.5 and box_iou((l,m,r,d),ox,oy,side)>=.5)
        yy=decoded(im,[[l,m],[r-1,m],[r-1,d-1],[l,d-1]],t) if score>=.5 else 0
        try:val,points,_=a.detectAndDecode(im)
        except UnicodeDecodeError:val,points='',a.detect(im)[1]
        cvhit=0
        if points is not None:
            v=points.reshape(-1,2)
            cvhit=int(box_iou([*v.min(0),*(v.max(0)+1)],ox,oy,side)>=.5)
        z=[int(val==t),cvhit,hit,yy,decoded(im,gt,t)]
        w.writerow([p['row'],p['id'],p['condition'],deg,*z])
        groups[(p['condition'],deg)].append(z)
for k,z in groups.items():print(k,np.sum(z,axis=0))
