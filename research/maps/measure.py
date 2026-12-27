"""Sliding 5x5 white occlusion. Run with --data and --weights pointing to QR Defects files."""
import os,sys,ctypes,csv,time,random,argparse,resource
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
    os.environ[k]='1'
if sys.platform=='darwin':
    lib=ctypes.CDLL(None)
    if lib.pthread_set_qos_class_self_np(17,0) or lib.qos_class_self()!=17: raise RuntimeError('background QoS')
else: os.nice(15)
import numpy as np,cv2 as cv,zxingcpp as zx
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(42)
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True)
p.add_argument('--weights',type=Path,required=True)
p.add_argument('--count',type=int,default=12)
p.add_argument('--method',choices=['base','net'],default='base')
p.add_argument('--duty',type=float,default=.62)
p.add_argument('--control',action='store_true',help='Reserved messages. Check timing patterns only.')
args=p.parse_args()
assert 0<args.duty<=.75 and 0<args.count<=99
data,w=args.data.resolve(),args.weights.resolve()
dest=Path(__file__).resolve().parent
os.chdir(dest)
reader=cv.QRCodeDetector()
if args.method=='base':
    wc=cv.wechat_qrcode_WeChatQRCode(*(str(w/item) for item in ('detect.prototxt','detect.caffemodel','sr.prototxt','sr.caffemodel')))
    names=['changed','cv_box','cv','exact_corners','wechat','zxing','iou_cv']
else:
    names=['yolo_box','yolo_decode','iou_yolo','confidence']
    os.environ['QR_WEIGHTS']=str(w/'qrdet-n.pt')
    from net import torch,model,Detect
    # The segmentation and bounding-box branches run independently. Skip masks after
    # verifying that box & score tensors are identical for a full and reduced pass.
    @torch.inference_mode()
    def predict(a):
        inp=torch.from_numpy(a).float()[None,None].repeat(1,3,1,1)/255
        if model.model[-1].__class__ != Detect:
            original=model(inp)[0][0][0,:5].clone()
            model.model[-1].__class__=Detect
            raw=model(inp)[0][0]
            assert torch.equal(raw,original)
            print("Identical detection output",raw.shape,flush=True)
            return raw.numpy()
        return model(inp)[0][0].numpy()
def iou(bounds):
    l,t,r,b=bounds
    overlap=max(0,min(r,x+s)-max(l,x))*max(0,min(b,y+s)-max(t,y))
    return float(overlap/((r-l)*(b-t)+s*s-overlap))
def result(f):
    try: v=f()
    except UnicodeDecodeError:return -1
    return int(v==text) if v else 0 if isinstance(v,str) else -1
def read(a):
    z=zx.read_barcode(a,formats=zx.BarcodeFormat.QRCode)
    return z.text if z else ''
def we(a):
    texts=wc.detectAndDecode(a)[0]
    return texts[0] if len(texts)==1 else ('#MULTI' if texts else '')
def process(im):
    if args.method=='base':
        try: value,pts,_=reader.detectAndDecode(im)
        except UnicodeDecodeError: value,pts='!invalid',reader.detect(im)[1]
        overlap=0
        if pts is not None:
            v=pts.reshape(-1,2)
            overlap=iou([*v.min(0),*(v.max(0)+1)])
        return [np.count_nonzero(im!=base)//36,int(overlap>=.5),result(lambda:value),
                result(lambda:reader.decode(im,quad)[0]),result(lambda:we(im)),result(lambda:read(im)),round(overlap,6)]
    pred=predict(im)
    a,b,c,d,score=pred[:5,pred[4].argmax()].tolist()
    l,t,r,u=max(0,a-c/2),max(0,b-d/2),min(320,a+c/2),min(320,b+d/2)
    overlap=iou((l,t,r,u))
    pts=np.float32([[[l,t],[r-1,t],[r-1,u-1],[l,u-1]]])
    return [int(score>=.5 and overlap>=.5),result(lambda:reader.decode(im,pts)[0]) if score>=.5 else 0,
            round(overlap,6),round(score,6)]
def positions():
    yield 0,0
    if args.control:
        yield from [(15,4),(15,5),(15,7),(15,9),(15,10),(7,15),(15,15),(4,4),(15,107),(7,115)]
        return
    for j in range(3,28):
        for i in range(3,28): yield i,j
with (data/'results.csv').open() as f: rows=list(csv.DictReader(f))
src=np.load(data/'scenes.npz')['image']
pool=[(idx,r) for idx,r in enumerate(rows) if r['version']=='3' and r['defect']=='clean' and all(r[k]=='1' for k in ('cv','exact_corners','zxing','wechat','yolo_decode'))]
assert len(pool)==99
sample=random.Random(20261226).sample(pool,args.count)
if args.control: sample=[v for v in pool if v not in sample]
print('ids',[r['id'] for _,r in sample], 'OpenCV',cv.__version__,'duty',args.duty,flush=True)
start=time.monotonic(); cpu=time.process_time()
folder=dest/(args.method+('-control' if args.control else ''))
folder.mkdir(exist_ok=True)
for k,(num,row) in enumerate(sample):
    target=folder/(row['id']+'.csv')
    if target.exists():continue
    base=255*(1-np.unpackbits(src[num],axis=1))
    text=row['text'];x,y,s=[int(row[a]) for a in ('x','y','size')]
    assert s==174
    quad=np.float32([[[x,y],[x+s-1,y],[x+s-1,y+s-1],[x,y+s-1]]])
    with target.with_suffix('.tmp').open('w') as f:
        out=csv.writer(f);out.writerow(['id','col','row',*names])
        t=time.process_time();clock=time.monotonic()
        for i,j in positions():
            if (dest/'PAUSE').exists():sys.exit('PAUSE')
            im=base.copy()
            # Control codes 107 and 115: erase only the indicated timing segment.
            if j==107:
                im[y+6*6:y+6*7,x+12*6:x+17*6]=255
            elif j==115:
                im[y+12*6:y+17*6,x+6*6:x+7*6]=255
            elif i:
                a=x+6*(i-3);b=y+6*(j-3);im[b:b+30,a:a+30]=255
            stats=process(im)
            out.writerow([row['id'],i,j,*stats])
            if i==0: assert all(v==1 for key,v in zip(names,stats) if key in ('cv','exact_corners','wechat','zxing','yolo_decode')),stats
            if i==27: f.flush()
            if time.process_time()-t>.085 or (i,j)==(27,27) or j==115:
                delay=(time.process_time()-t)/args.duty - (time.monotonic()-clock)
                time.sleep(max(.002,delay))
                t=time.process_time();clock=time.monotonic()
    target.with_suffix('.tmp').replace(target)
    elapsed=time.monotonic()-start
    if not args.control or (k+1)%10==0 or k+1==len(sample): print(k+1,row['id'],round(elapsed,1),'s',round((time.process_time()-cpu)/elapsed,3),'core','maxrss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
