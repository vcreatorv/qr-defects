"""Контрольная серия для последовательного чтения. Независимые тексты, версия 4."""
import csv, random, string
from pathlib import Path
import cv2 as cv
import numpy as np
import qrcode
cv.setNumThreads(1)
out=Path('holdout')
out.mkdir(exist_ok=True)
rng=random.Random(80719)
images=[]
with (out/'index.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('row id text condition angle pitch x y size'.split())
    for i in range(100):
        text='TEST-'+''.join(rng.choices(string.ascii_uppercase+string.digits,k=18))
        qr=qrcode.QRCode(version=4,error_correction=qrcode.constants.ERROR_CORRECT_Q,box_size=1,border=0)
        qr.add_data(text,optimize=0)
        qr.make(fit=False)
        grid=255*(1-np.asarray(qr.get_matrix(),dtype=np.uint8))
        pitch=rng.choice([4,5,6])
        s=33*pitch
        deg=rng.choice([-15,-8,8,15])
        cx,cy=rng.randint(226,260),rng.randint(202,241)
        x,y=cx-s//2,cy-s//2
        for name in ['clean_none','black_TL','black_C','stripe_0']:
            a=np.full((448,448),255,dtype=np.uint8)
            b=grid.copy()
            if name=='black_TL':b[1:6,1:6]=0
            if name=='black_C':b[14:19,14:19]=0
            if name=='stripe_0':b[:,16]=255
            a[y:y+s,x:x+s]=b.repeat(pitch,axis=0).repeat(pitch,axis=1)
            mat=cv.getRotationMatrix2D((x+(s-1)/2,y+(s-1)/2),deg,1)
            a=cv.warpAffine(a,mat,(448,448),flags=cv.INTER_LINEAR,borderValue=255)
            for t,pt in [('REF %04d'%(1700+i),(20,46)),('QC %03d'%i,(290,46)),('BATCH %03d'%i,(28,424))]:
                cv.putText(a,t,pt,cv.FONT_HERSHEY_SIMPLEX,.9,25,2,cv.LINE_AA)
            for h in (63,382):cv.line(a,(22,h),(424,h),45,2)
            jpg=cv.imencode('.jpg',a,[cv.IMWRITE_JPEG_QUALITY,80])[1]
            w.writerow([len(images),i,text,name,deg,pitch,x,y,s])
            images.append(cv.imdecode(jpg,cv.IMREAD_GRAYSCALE))
np.savez_compressed(out/'scenes.npz',image=np.array(images))
