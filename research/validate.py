"""Последовательное чтение с резервом только при пустом ответе."""
from pathlib import Path
import csv, cv2 as cv, numpy as np, zxingcpp as zx
from collections import defaultdict
cv.setNumThreads(1)
def rows(f):
    with open(f) as src:return list(csv.DictReader(src))
root=Path('holdout')
d=rows(root/'index.csv')
boxes=rows(root/'boxes.csv')
images=np.load(root/'scenes.npz')['image']
assert len(set(p['text'] for p in d))==100
assert not set(p['text'] for p in d).intersection(p['text'] for p in rows('design.csv'))
reader=cv.QRCodeDetector()
def read(im,b=None):
    l,t,r,u=0,0,im.shape[1],im.shape[0]
    if b:
        if float(b['score'])<.5:return ''
        l,t,r,u=[int(round(float(b[k]))) for k in ('left','top','right','bottom')]
    yy,xx=np.where(im[t:u,l:r]<128)
    if len(yy)<4:return ''
    pts=cv.boxPoints(cv.minAreaRect(np.float32(np.stack([xx+l,yy+t],axis=1))))
    pts=np.roll(pts,-np.argmin(pts.sum(axis=1)),axis=0)
    try:return reader.decode(im,pts[None])[0]
    except (UnicodeDecodeError,cv.error):return ''
def first(im):
    z=zx.read_barcode(im,formats=zx.BarcodeFormat.QRCode)
    return z.text if z else ''
g=defaultdict(list)
with (root/'results.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('row id condition zxing refined global cascade wrong_cascade reserve cascade_global'.split())
    for i,(im,p,b) in enumerate(zip(images,d,boxes,strict=True)):
        assert i==int(p['row'])==int(b['row'])
        a=first(im)
        c=read(im,b)
        u=read(im)
        t=p['text']
        r=a or c
        result=[int(x) for x in (a==t,c==t,u==t,r==t,bool(r) and r!=t,not a,(a or u)==t)]
        w.writerow([i,p['id'],p['condition'],*result])
        g[p['condition']].append(result)
        g['all'].append(result)
for k,v in g.items():print(k,np.sum(v,axis=0))
