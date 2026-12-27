"""Verify paired measurements, render vector heatmaps and export their tabular values."""
import os,sys,csv,json,collections,random
from pathlib import Path
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from PIL import Image
import pypdfium2 as pdf
root=Path(__file__).resolve().parent
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
data=Path(sys.argv[1]).resolve()
def read(f):
    with f.open(encoding='utf-8') as fh:return list(csv.DictReader(fh))
def save(name,rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as fh:
        w=csv.DictWriter(fh,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
ref=read(data/'results.csv')
imgs=np.load(data/'scenes.npz')['image']
original={r['id']:(j,r) for j,r in enumerate(ref) if r['version']=='3' and r['defect']=='clean'}
pool=[i for i,(_,r) in original.items() if all(r[k]=='1' for k in ('cv','exact_corners','wechat','zxing','yolo_decode'))]
assert len(pool)==99
keys=['cv','zxing','wechat','yolo_decode','cv_box','exact_corners','yolo_box']
test=random.Random(20261226).sample(pool,12)
hold=[i for i in pool if i not in test]
assert not set(test)&set(hold)
def matrix(i):
    j,row=original[i];x,y=int(row['x']),int(row['y'])
    return np.unpackbits(imgs[j],axis=1)[y:y+174:6,x:x+174:6]
def grid(i):
    m=matrix(i)
    return ''.join(map(str,m.ravel()))
def get(i,method):
    rows=read(root/method/(i+'.csv'))
    assert all(r['id']==i for r in rows)
    assert rows[0]['col']==rows[0]['row']=='0'
    for k in keys:
        if k in rows[0]:assert rows[0][k]=='1'
    return rows[1:]
tot=[]; matches=0; miss=[]
refpts={'TL':(4,4),'TR':(26,4),'BL':(4,26),'BR':(26,26),'C':(15,15)}
mats=[]
ordered=[(c,r)for r in range(3,28)for c in range(3,28)]
for i in test:
    base,net=get(i,'base'),get(i,'net')
    mat=matrix(i)
    records=[]
    for coord,a,b in zip(ordered,base,net,strict=True):
        assert (int(a['col']),int(a['row']))==coord==(int(b['col']),int(b['row']))
        x,y=coord
        assert int(a['changed'])==mat[y-3:y+2,x-3:x+2].sum()
        row={**a,**b};records.append(row);tot.append(row)
    for r in [a for a in ref if a['id']==i and a['version']=='3' and a['defect']=='white']:
        a=records[ordered.index(refpts[r['zone']])]
        for key in keys+['changed']:
            if int(a[key])!=int(r[key]):miss.append((i,r['zone'],key,r[key],a[key]))
        matches+=1
    mats.append(np.array([[int(a[k]) for a in records] for k in keys+['changed']]))
print('reference',matches,'nonmatching fields',miss[:7])
assert not miss and matches==60
A=np.array(mats).reshape(12,len(keys)+1,25,25)
assert A.shape==(12,8,25,25)
assert np.isin(A[:,:-1],[-1,0,1]).all()
scores=(A[:,:-1]==1).sum(0); M=dict(zip(keys,scores))
save('measurements.csv',tot)
save('positions.csv',[dict(col=c,row=r,n=12,**{k:int(M[k][r-3,c-3]) for k in keys},
                            changed_sum=int(A[:,-1,r-3,c-3].sum()))for c,r in ordered])
for k,m in M.items():
    print(k,'correct',m.sum(),'of',len(tot),'zones 0/partial/12',int((m==0).sum()),int(((m>0)&(m<12)).sum()),int((m==12).sum()),'wrong',int((A[:,keys.index(k)]==-1).sum()))
    print('row7',m[4].tolist(),'col7',m[:,4].tolist())
    print('top',m[2:7,8:17].sum(),'left',m[8:17,2:7].sum(),'of 540')
print('paired cv',collections.Counter(tuple(x) for x in np.array([A[:,keys.index(k)] for k in ['cv_box','cv','exact_corners','yolo_decode']]).reshape(4,-1).T.tolist()))
print('joint fail all',int((~(A[:,:4]==1).any(1)).sum()))
conditions=[(15,4),(15,5),(15,7),(15,9),(15,10),(7,15),(15,15),(4,4),(15,107),(7,115)]
ct=[]
for i in hold:
    for (c,r),q in zip(conditions,get(i,'base-control'),strict=True):
        assert (c,r)==(int(q['col']),int(q['row']))
        if r==107:q.update(row=7,shape='5x1')
        elif r==115:q.update(row=15,shape='1x5')
        else:q.update(shape='5x5')
        ct.append(q)
save('controls.csv',ct)
for idx in range(len(conditions)):
    g=ct[idx::len(conditions)]
    print('control',g[0]['col'],g[0]['row'],g[0]['shape'],[sum(int(e[k])==1 for e in g) for k in ['cv_box','cv','exact_corners','zxing','wechat']])
# Maps are rendered without smoothing. Colour is the exact-match count, out of twelve.
palette=['#AF342A','#C74A2D','#DE673A','#EA8953','#F2AE6D','#F9CC8C','#FCE6AA','#DBE7A9','#AFD7A0','#80C69D','#49B29D','#22968C','#04776F']
fonts=Path(os.getenv('QR_FONT_DIR','/System/Library/Fonts/Supplemental'))
for key,font in [('normal','Arial'),('bold','Arial Bold'),('roman','Times New Roman'),('rb','Times New Roman Bold')]:
    pdfmetrics.registerFont(TTFont(key,str(fonts/(font+'.ttf'))))
navy='#112836';quiet='#344F5F';edge='#91A7AB'
def canvas(name,w,h):
    global doc,H,W
    W,H=w,h
    doc=Canvas(str(out/(name+'.pdf')),pagesize=(w,h),invariant=1)
    doc.setTitle('Влияние положения пятна на чтение QR-кода')
    doc.setAuthor('В. С. Нагапетян')
def tx(x,y,s,size=10,b='normal',color=navy,align='left'):
    doc.setFillColor(HexColor(color))
    doc.setFont(b,size)
    fn={'left':doc.drawString,'right':doc.drawRightString,'center':doc.drawCentredString}[align]
    fn(x,H-y,str(s))
def rect(x,y,w,h,color):
    doc.setFillColor(HexColor(color))
    doc.rect(x,H-y-h,w,h,stroke=0,fill=1)
def line(x,y,xx,yy,color=navy,width=.5):
    doc.setStrokeColor(HexColor(color));doc.setLineWidth(width);doc.line(x,H-y,xx,H-yy)
def savefig(name,scale=2):
    doc.save()
    f=pdf.PdfDocument(out/(name+'.pdf')); assert len(f)==1
    f[0].render(scale=scale).to_pil().save(out/(name+'.png'));f.close()
def legend(cx,y,sw,fs=10,font='normal',color=navy):
    for i in range(13):rect(cx+(i-6.5)*sw,y,sw+.07,10,palette[i])
    for k in [0,3,6,9,12]:tx(cx+(k-6)*sw,y+23,str(k*100//12)+' %',fs,font,color,'center')
def mapdraw(key,x,y,step,fs=10,font='normal',color=quiet):
    m=M[key]
    for j in range(25):
        for i in range(25):rect(x+i*step,y+j*step,step+.06,step+.06,palette[m[j,i]])
    for c in [3,7,11,15,19,23,27]:
        pos=(c-2.5)*step
        tx(x+pos,y+step*25+fs+5,c,fs,font,color,'center')
        tx(x-6,y+pos+.33*fs,c,fs,font,color,'right')
    for v in (0,25):
        line(x,y+v*step,x+25*step,y+v*step,color,.4)
        line(x+v*step,y,x+v*step,y+25*step,color,.4)
panels=['cv','yolo_decode','zxing','wechat']
labels={'cv':'OpenCV','zxing':'ZXing-C++','wechat':'WeChat QRCode','yolo_decode':'QRDet-N и OpenCV','cv_box':'Локализация OpenCV','exact_corners':'OpenCV по точным углам','yolo_box':'Локализация QRDet-N'}
canvas('QR-maps',640,792)
tx(29,38,'Как положение пятна влияет на чтение QR-кода',23,'bold')
tx(29,62,'Белое пятно 5 × 5 модулей  ·  QR-код версии 3  ·  Уровень коррекции Q',13,'normal',quiet)
tx(29,96,'Доля верно прочитанных сообщений',12,'bold')
legend(458,81,20,10)
for n,key in enumerate(panels):
    x=51+305*(n%2);y=151+304*(n//2)
    tx(x,y-13,labels[key],14,'bold')
    tx(x+250,y-13,('%.1f' % (M[key].mean()*100/12)).replace('.',',')+' %',13,'normal',quiet,'right')
    mapdraw(key,x,y,10)
line(29,740,610,740,edge)
tx(29,757,'Каждая ячейка показывает результат для 12 кодов. По горизонтали указан столбец центра пятна,',11)
tx(29,771,'по вертикали – строка. Отсчёт с 1 от левого верхнего угла. Справа от названия – среднее по карте.',11)
savefig('QR-maps')
paper_labels={'cv':'Штатный поиск','yolo_decode':'Внешний детектор',
              'zxing':'Универсальный декодер','wechat':'Масштабирование'}
canvas('QR-figure',490,549)
for n,key in enumerate(panels):
    x=24+243*(n%2);y=24+246*(n//2)
    tx(x+100,y-8,paper_labels[key],16,'rb','#000000','center')
    mapdraw(key,x,y,8,13,'roman','#000000')
tx(245,508,'Доля верно прочитанных сообщений',14,'roman','#000000','center')
legend(245,515,20,13,'roman','#000000')
savefig('QR-figure',2.5)
canvas('QR-stages',768,364)
tx(20,30,'На каком этапе OpenCV перестаёт читать код',20,'bold')
tx(20,53,'Для тех же 7 500 кадров сравниваются обнаружение, чтение и повторное чтение по известным углам.',12)
for n,(key,title) in enumerate(zip(['cv_box','cv','exact_corners'],['Код найден, IoU ≥ 0,5','Код прочитан','Код прочитан по точным углам'])):
    x=35+250*n;tx(x+100,88,title,12,'bold',navy,'center')
    mapdraw(key,x,100,8,10)
tx(20,343,'Доля успешных попыток в каждой позиции',12,'bold')
legend(562,329,22,10)
savefig('QR-stages')
obj={'names':labels,'order':panels+['cv_box','exact_corners','yolo_box'],'counts':{k:v.tolist() for k,v in M.items()},
     'qr':[grid(i) for i in test],'ids':test,'palette':palette,'results':{k:[''.join('1' if j==1 else '0' if j==0 else 'x' for j in v.flatten()) for v in A[:,n]] for n,k in enumerate(keys)}}
if (root/'index.html').exists():
    html=(root/'index.html').read_text().replace('%%%DATA%%%',json.dumps(obj,ensure_ascii=False,separators=(',',':')))
    (out/'QR-explorer.html').write_text(html)
# Extra diagnostic on the 87 unused messages. Show just three erased modules.
for ident in hold:
    g=matrix(ident)
    assert g[6,12:17].tolist()==g[12:17,6].tolist()==[1,0,1,0,1]
refcost=ct[8::10]+ct[9::10]
assert len(refcost)==174 and all(int(q['changed'])==3 for q in refcost)
canvas('QR-control',676,428)
tx(26,35,'Три стёртых модуля на линии синхронизации',22,'bold')
tx(26,59,'Число верно прочитанных сообщений на 87 других QR-кодах версии 3, уровень коррекции Q.',12,'normal',quiet)
line(338,80,338,372,edge,.6)
for n,title in enumerate(['Горизонтальная линия','Вертикальная линия']):
    xc=174+328*n
    tx(xc,97,title,15,'bold',navy,'center')
    g=matrix(hold[0]).copy()
    if n==0:coords=[(i,6) for i in (12,14,16)]
    else:coords=[(6,j) for j in (12,14,16)]
    for i,j in coords:g[j,i]=0
    s=5.7; ox=xc-s*14.5;oy=119
    for j,i in np.argwhere(g==1):rect(ox+i*s,oy+j*s,s+.04,s+.04,'#142632')
    for i,j in coords:rect(ox+i*s,oy+j*s,s,s,'#FF7245')
    block=ct[8+n::10]
    for j,(method,key) in enumerate([('OpenCV','cv'),('OpenCV по точным углам','exact_corners'),('ZXing-C++','zxing'),('WeChat QRCode','wechat')]):
        count=sum(int(q[key])==1 for q in block)
        tx(xc-130,313+19*j,method,12)
        tx(xc+129,313+19*j,str(count)+' из '+str(len(block)),12,'bold','#A23122' if count==0 else '#076C61','right')
line(26,386,650,386,edge)
rect(26,399,10,10,'#FF7245')
tx(44,408,'В опыте эти модули были белыми. Цветом они выделены только на схеме.',12)
savefig('QR-control')

# Two otherwise identical symbols. Orange squares mark the modules made white in each test.
canvas('timing',248,111)
for ix,tag in enumerate(('а','б')):
    sx=13+125*ix
    sy=3
    side=3.06
    g=matrix(hold[0])
    for j,i in np.argwhere(g==1):
        marked=(j==6 and i in (12,14,16)) if ix==0 else (i==6 and j in (12,14,16))
        rect(sx+i*side,sy+j*side,side+.02,side+.02,'#EC5800' if marked else '#000000')
    tx(sx+14.5*side,105,tag,10,'roman','#000000','center')
savefig('timing',4)
