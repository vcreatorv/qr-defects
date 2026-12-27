"""Контроль роли одного модуля в центре горизонтальной линии синхронизации."""
import os,sys,time,csv,ctypes
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENCV_FOR_THREADS_NUM'):
    os.environ[v]='1'
if sys.platform=='darwin': ctypes.CDLL(None).pthread_set_qos_class_self_np(17,0)
import numpy as np, cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(42)
root=Path(__file__).resolve().parent
data=root.parent
images=np.load(data/'scenes.npz')['image']
with (data/'results.csv').open() as f:rows=list(csv.DictReader(f))
qr=cv.QRCodeDetector()
def decode(frame):
    try: val=qr.decode(frame,quad)[0]
    except UnicodeDecodeError:return -1
    return int(val==q['text']) if not val or val==q['text'] else -1
def transitions(im):
    # Ideal horizontal profile from the last dark cell of the top-left finder pattern to the quiet zone.
    v=im[y+39,x+39:x+s+6:6]
    return int((v[1:]!=v[:-1]).sum())
def img(i):return 255*(1-np.unpackbits(images[i],axis=1))
records=[]
for i,q in enumerate(rows):
    if q['defect']!='clean':continue
    t=time.process_time()
    x,y,s=[int(q[n]) for n in ('x','y','size')]
    quad=np.float32([[[x,y],[x+s-1,y],[x+s-1,y+s-1],[x,y+s-1]]])
    pristine=img(i)
    j=i+12
    assert rows[j]['zone']=='0' and rows[j]['defect']=='stripe' and rows[j]['text']==q['text']
    stripe=img(j)
    left=x+s//2-3
    key=np.s_[y+36:y+42,left:left+6]
    assert (pristine[key]==0).all() and (stripe[key]==255).all()
    only=pristine.copy();only[key]=255
    restored=stripe.copy();restored[key]=0
    results=[decode(z) for z in (pristine,stripe,only,restored)]
    assert results[0]==int(q['exact_corners']) and results[1]==int(rows[j]['exact_corners'])
    records.append([q['id'],q['version'],transitions(pristine),transitions(stripe),*results])
    time.sleep(max(.006,time.process_time()-t))
with (root/'stripe.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('id version clean_transitions stripe_transitions clean stripe only_cell restored_cell'.split())
    w.writerows(records)
for v in ('2','3','5'):
    a=[r for r in records if r[1]==v]
    print(v,len(a),set(tuple(r[2:4]) for r in a),np.array([r[4:] for r in a]).sum(0))
