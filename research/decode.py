"""Проверка трёх средств чтения и резервного декодера."""
import numpy as np, csv, cv2 as cv, zxingcpp as zx
from pathlib import Path
cv.setNumThreads(1)
cv.setRNGSeed(42)
a=cv.QRCodeDetector()
b=cv.wechat_qrcode_WeChatQRCode('detect.prototxt','detect.caffemodel','sr.prototxt','sr.caffemodel')
def box_iou(box,x,y,s):
    l,t,r,d=box
    area=max(0,min(x+s,r)-max(x,l))*max(0,min(y+s,d)-max(t,y))
    return area/(s*s+(r-l)*(d-t)-area)
def read(im):
    z=zx.read_barcode(im,formats=zx.BarcodeFormat.QRCode)
    return z.text if z else ''
if __name__=='__main__':
    images=np.load('scenes.npz')['image']
    with open('design.csv') as fi, open('decoded.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('row iou_cv cv exact_corners wechat zxing fallback wrong_cv wrong_wechat wrong_zx'.split())
        for j,p in enumerate(csv.DictReader(fi)):
            im=255*(1-np.unpackbits(images[j],axis=1))
            x,y,s=[int(p[a]) for a in ('x','y','size')]
            t=p['text']
            xy=np.array([[[x,y],[x+s-1,y],[x+s-1,y+s-1],[x,y+s-1]]],dtype=np.float32)
            try: val,points,_=a.detectAndDecode(im)
            except UnicodeDecodeError: val,points='!invalid!',a.detect(im)[1]
            overlap=0.
            if points is not None:
                v=points.reshape(-1,2)
                overlap=box_iou([*v.min(0),*(v.max(0)+1)],x,y,s)
            try: known=a.decode(im,xy)[0]
            except UnicodeDecodeError: known='!invalid!'
            try: wc=list(b.detectAndDecode(im)[0])
            except UnicodeDecodeError: wc=['!invalid!']
            z=read(im)
            w.writerow([j,round(float(overlap),6),int(val==t),int(known==t),int(wc==[t]),int(z==t),
                        int((val or z)==t),int(bool(val) and val!=t),int(bool(wc) and wc!=[t]),int(bool(z) and z!=t)])
            if j%200==0:f.flush()
