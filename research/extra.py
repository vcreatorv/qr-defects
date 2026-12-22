import numpy as np
import csv, zxingcpp as zx
from collections import defaultdict
def table(name):
    with open(name) as f:return list(csv.DictReader(f))
base=table('design.csv')
g=defaultdict(list)
for folder in ['angle','label']:
    index=table(folder+'/index.csv')
    ims=np.load(folder+'/scenes.npz')['image']
    with open(folder+'/independent.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','angle','exact_zxing','wrong_zxing'])
        for im,ix in zip(ims,index):
            text=base[int(ix['row'])]['text']
            z=zx.read_barcode(im,formats=zx.BarcodeFormat.QRCode)
            ok=int(z is not None and z.text==text)
            w.writerow([ix['row'],ix['angle'],ok,int(z is not None and not ok)])
            g[(folder,ix['condition'])].append(ok)
for k,v in g.items():print(k,len(v),sum(v))
