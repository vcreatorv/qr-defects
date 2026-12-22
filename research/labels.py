"""Отдельный контроль на этикетках со строками текста. Фон не закрывает сам код."""
import csv
from pathlib import Path
import cv2 as cv
import numpy as np
cv.setNumThreads(1)
out=Path('label')
out.mkdir(exist_ok=True)
imgs=np.load('angle/scenes.npz')['image']
new=[]
with open('angle/index.csv') as f, (out/'index.csv').open('w',newline='') as g:
    r=csv.DictReader(f)
    w=csv.DictWriter(g,fieldnames=r.fieldnames)
    w.writeheader()
    for p,im in zip(r,imgs):
        i=int(p['id'])
        x,y,s=map(int,(p['x'],p['y'],p['size']))
        tx,ty=158-x,142-y
        a=np.full((448,448),255,dtype=np.uint8)
        a[122:336,138:352]=im[y-20:y+s+20,x-20:x+s+20]
        lines=[('LOT %03d'%i,(24,45),1.12,2),('BATCH / %02d'%((7*i+3)%100),(234,44),.83,2),
               ('A-%03d'%(800+i),(22,210),.86,2),('UNIT',(22,244),.8,2),
               ('ID %06d'%(30000+i),(26,416),.9,2),('12 / 2026',(248,416),1.0,2)]
        for t,pt,scale,th in lines:cv.putText(a,t,pt,cv.FONT_HERSHEY_SIMPLEX,scale,25,th,cv.LINE_AA)
        for h in (65,365):cv.line(a,(22,h),(424,h),45,2)
        p['x'],p['y']=158,142
        w.writerow(p)
        new.append(a)
np.savez_compressed(out/'scenes.npz',image=np.array(new))
