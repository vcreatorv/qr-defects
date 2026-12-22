"""Дополнительный контроль переносимости. Выбор условий после основного опыта."""
import numpy as np
import csv, cv2 as cv
from pathlib import Path
cv.setNumThreads(1)
root=Path('angle')
root.mkdir(exist_ok=True)
images=np.load('scenes.npz')['image']
out=[]
with open('design.csv') as f,open(root/'index.csv','w',newline='') as g:
    w=csv.writer(g)
    w.writerow(('row','id','condition','angle','x','y','size'))
    for j,p in enumerate(csv.DictReader(f)):
        tag=p['defect']+'_'+p['zone']
        if p['version']!='3' or tag not in ['clean_none','black_TL','black_C','stripe_0']:continue
        im=255*(1-np.unpackbits(images[j],axis=1))
        x,y,s=[int(p[a]) for a in ('x','y','size')]
        for deg in (5,10):
            mat=cv.getRotationMatrix2D((x+(s-1)/2,y+(s-1)/2),deg,1)
            out.append(cv.warpAffine(im,mat,(320,320),flags=cv.INTER_LINEAR,borderValue=255))
            w.writerow([j,p['id'],tag,deg,x,y,s])
np.savez_compressed(root/'scenes.npz',image=np.array(out))
