"""Генератор парных условий для QR-кодов. Запускать в каталоге исследования."""
import csv
import random
import string
from pathlib import Path
import numpy as np
import qrcode

def samples():
    rng=random.Random(271828)
    layout=random.Random(314159)
    for i in range(100):
        text='TEST-'+''.join(rng.choices(string.ascii_uppercase+string.digits,k=18))
        for version in (2,3,5):
            qr=qrcode.QRCode(version=version,error_correction=qrcode.constants.ERROR_CORRECT_Q,
                             box_size=1,border=0)
            qr.add_data(text,optimize=0)
            qr.make(fit=False)
            base=255*(1-np.asarray(qr.get_matrix(),dtype=np.uint8))
            n=len(base)
            assert n==17+4*version
            size=6*n
            x,y=[layout.randint(24,320-size-24) for _ in range(2)]
            c=n//2
            areas=[('clean','none',0,0,0,0,255)]
            for loc,xx,yy in [('TL',3,3),('TR',n-4,3),('BL',3,n-4),('BR',n-4,n-4),('C',c,c)]:
                for defect,color in [('white',255),('black',0)]:
                    areas.append((defect,loc,xx-2,yy-2,5,5,color))
            for j in [-1,0,1]:
                areas.append(('stripe',str(j),c+j,0,1,n,255))
            for defect,loc,u,v,w,h,color in areas:
                grid=base.copy()
                grid[v:v+h,u:u+w]=color
                canvas=np.full((320,320),255,dtype=np.uint8)
                canvas[y:y+size,x:x+size]=grid.repeat(6,axis=0).repeat(6,axis=1)
                yield (i,text,version,defect,loc,x,y,size,int(np.sum(grid!=base))),canvas
if __name__=='__main__':
    all_rows,images=zip(*samples())
    with open('design.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('id text version defect zone x y size changed'.split())
        w.writerows(all_rows)
    images=np.array(images)
    np.savez_compressed('scenes.npz',image=np.packbits(images==0,axis=2))
    print(images.shape)
