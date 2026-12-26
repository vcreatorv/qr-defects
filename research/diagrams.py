"""Illustrations built from the saved QR Defects images and experimental logs."""
from pathlib import Path
import csv, os
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from PIL import Image

root = Path(__file__).resolve().parent
out = root.parent / 'figures'
font = os.environ.get('QR_FONT', '/System/Library/Fonts/Supplemental/Times New Roman.ttf')
pdfmetrics.registerFont(TTFont('Roman',font))
dark = '#000000'
def data(name):
    with (root/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def canvas(name,h):
    return Canvas(str(out/(name+'.pdf')),pagesize=(250,h),invariant=1)
def label(x,y,s,color=dark,size=9,center=False):
    c.setFillColor(HexColor(color))
    c.setFont('Roman',size)
    (c.drawCentredString if center else c.drawString)(x,y,s)
def stroke(x,y,w,h,col,width=0.7):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(width)
    c.rect(x,y,w,h,stroke=1,fill=0)
def fill(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,y,w,h,stroke=0,fill=1)
rows = data('results.csv')
idx = next(i for i,r in enumerate(rows) if r['version']=='3' and r['defect']=='clean')
r = rows[idx]
x,y = int(r['x']),int(r['y'])
img = 1-np.unpackbits(np.load(root/'scenes.npz')['image'][idx],axis=1)
a = img[y:y+174:6,x:x+174:6]
assert a.shape == (29,29)
c=canvas('structure',108)
scale=2.8
offset=13.4
finder, timing, alignment = '#154E87', '#BC5007', '#007667'
# Coordinates refer to the 29 x 29 symbol of version 3, excluding its quiet zone.
regions = [
    (0, 0, 7, 7, finder), (22, 0, 7, 7, finder), (0, 22, 7, 7, finder),
    (8, 6, 13, 1, timing), (6, 8, 1, 13, timing), (20, 20, 5, 5, alignment)
]
for j,i in np.argwhere(a==0):
    ink = next((ink for u,v,w,h,ink in regions if u<=i<u+w and v<=j<v+h),dark)
    fill(offset+i*scale,offset+(28-j)*scale,scale,scale,ink)
for u,v,w,h,ink in regions:
    stroke(offset+u*scale-.58,offset+(29-v-h)*scale-.58,
           w*scale+1.16,h*scale+1.16,ink,.58)
c.setDash(2,2)
stroke(2.2,2.2,103.6,103.6,dark,.42)
c.setDash()
def leader(i,j,name,ink=dark):
    x,y=offset+i*scale,offset+(29-j)*scale
    for color,width in [('#FFFFFF',1.9),(ink,.74)]:
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x,y,127,y)
    label(131,y-3.3,name,dark,10.1)
leader(29.2,1,'Поисковый маркер',finder)
leader(21.2,6.5,'Линия синхронизации',timing)
leader(16,14.5,'Область кодирования')
leader(25.2,22.5,'Маркер выравнивания',alignment)
leader(31,29.5,'Свободное поле')
c.save()

c=canvas('holdout',95)
meta=data('holdout/index.csv')
samples=np.load(root/'holdout/scenes.npz')['image']
for j,angle in enumerate([8,-15,15]):
    i=next(i for i,r in enumerate(meta) if r['condition']==['black_TL','black_C','stripe_0'][j] and int(r['angle'])==angle and int(r['pitch'])==4+j)
    c.drawImage(ImageReader(Image.fromarray(samples[i])),1+j*84,13,80,80)
    stroke(1+j*84,13,80,80,'#A9B0B8',.4)
    label(41+j*84,2.3,f'{angle}°, {4+j} пикс./модуль'.replace('-','−'),dark,8.65,True)
c.save()
