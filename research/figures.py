from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image
import numpy as np,csv
dest=Path('../figures')
dest.mkdir(exist_ok=True)
font=Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')
if not font.exists():
    import os
    font=Path(os.environ['QR_FONT'])
pdfmetrics.registerFont(TTFont('text',str(font)))
def panel(name,w,h):
    p=Canvas(str(dest/name),pagesize=(w,h),invariant=1)
    p.setFont('text',9)
    return p
def put(p,img,x,y,size,caption):
    p.drawImage(ImageReader(Image.fromarray(img)),x,y,size,size)
    p.drawCentredString(x+size/2,y-9,caption)
def table(path):
    with open(path) as f:return list(csv.DictReader(f))
im=np.load('scenes.npz')['image']
meta=table('design.csv')
p=panel('cases.pdf',250,181)
for i,(j,caption) in enumerate([(0,'а'),(1,'б'),(2,'в'),(10,'г'),(12,'д'),(13,'е')]):
    r=14+j
    img=255*(1-np.unpackbits(im[r],axis=1))
    x,y,s=[int(meta[r][k]) for k in ('x','y','size')]
    put(p,img[y-12:y+s+12,x-12:x+s+12],3+83*(i%3),102-91*(i//3),78,caption)
p.save()
p=panel('geometry.pdf',250,132)
a=np.load('label/scenes.npz')['image'][3]
put(p,a,0,11,120,'а')
put(p,a,129,11,120,'б')
import cv2 as cv
b=table('label/boxes.csv')[3]
l,t,r,u=[float(b[k]) for k in ('left','top','right','bottom')]
x0,y0,x1,y1=map(round,(l,t,r,u))
yy,xx=np.where(a[y0:y1,x0:x1]<128)
points=cv.boxPoints(cv.minAreaRect(np.float32(np.stack([xx+x0,yy+y0],axis=1))))
for offset,poly in [(0,[(l,t),(r,t),(r,u),(l,u)]),(129,points)]:
    p.setStrokeColorRGB(0.78,0.12,0.03)
    p.setLineWidth(1.15)
    path=p.beginPath()
    for i,(x,y) in enumerate(poly):
        (path.moveTo if i==0 else path.lineTo)(float(offset+x*120/448),float(11+(448-y)*120/448))
    path.close()
    p.drawPath(path)
p.save()
rows=table('results.csv')
p=panel('read.pdf',246,153)
p.setFont('text',8.5)
def bar(x,y,length,shade):
    p.setFillColorRGB(*shade)
    p.rect(x,y,length,6,fill=1,stroke=0)
    p.setFillColorRGB(0,0,0)
dark=(.10,.24,.39)
light=(.72,.34,.08)
bar(8,140,11,dark)
p.drawString(23,140,'обнаружено')
bar(110,140,11,light)
p.drawString(125,140,'прочитано верно')
for j,(name,loc) in enumerate([('Без дефекта',['none']),('На маркере',['TL','TR','BL']),('Вне маркеров',['BR','C']),('По центру',['0']),('Со сдвигом',['1','-1'])]):
    group=[r for r in rows if r['zone'] in loc]
    y=120-26*j
    p.drawString(3,y-5,name)
    for k,(key,c) in enumerate([('cv_box',dark),('cv',light)]):
        rate=sum(int(t[key]) for t in group)/len(group)
        bar(65,y-k*9,145,(.93,.93,.93))
        bar(65,y-k*9,rate*145,c)
        p.drawRightString(244,y-k*9,('%.2f'%(100*rate)).replace('.',','))
p.save()
