"""Проверка предположения о форме области. Сравнение с рамкой по тёмным пикселям."""
from collections import defaultdict
import cv2 as cv, csv
import numpy as np
cv.setNumThreads(1)
reader=cv.QRCodeDetector()
def rows(f):
    with open(f) as src:return list(csv.DictReader(src))
def refine(im,text,b=None):
    left,top,right,bottom=0,0,im.shape[1],im.shape[0]
    if b is not None:
        if float(b['score'])<.5:return 0
        left,top,right,bottom=[int(round(float(b[k]))) for k in ('left','top','right','bottom')]
    y,x=np.where(im[top:bottom,left:right]<128)
    if len(y)<4:return 0
    rect=cv.minAreaRect(np.float32(np.stack([x+left,y+top],axis=1)))
    pts=cv.boxPoints(rect)
    a=np.argmin(np.sum(pts,axis=1))
    pts=np.roll(pts,-a,axis=0)
    try:return int(reader.decode(im,pts[None])[0]==text)
    except (UnicodeDecodeError,cv.error):return 0
base=rows('results.csv')
import sys
label='--label' in sys.argv
with open('label/refine.csv' if label else 'refine.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['row','angle','id','defect','zone','full','in_box'])
    for folder in (['label/'] if label else ['angle/','']):
        images=np.load(folder+'scenes.npz')['image']
        boxes=rows(folder+'boxes.csv')
        ix=rows(folder+'index.csv') if folder else [{'row':i,'angle':0} for i in range(len(base))]
        assert len(ix)==len(images)==len(boxes)
        groups=defaultdict(list)
        for k,(idx,b) in enumerate(zip(ix,boxes)):
            j,deg=int(idx['row']),int(idx['angle'])
            im=images[k] if deg else 255*(1-np.unpackbits(images[k],axis=1))
            p=base[j]
            vals=refine(im,p['text']),refine(im,p['text'],b)
            w.writerow([j,deg,p['id'],p['defect'],p['zone'],*vals])
            groups[(deg,p['defect'],p['zone'])].append(vals)
        for name,z in groups.items():print(name,np.sum(z,axis=0))
