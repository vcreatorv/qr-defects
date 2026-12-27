"""Самопроверка по сохранённым данным и журналам без сети и повторного инференса."""
import csv, numpy as np
from collections import Counter
def rows(file):
    with open(file,encoding='utf8') as f:return list(csv.DictReader(f))
def total(group,fields):
    return [sum(int(i[k]) for i in group) for k in fields.split()]
r=rows('results.csv')
for folder,n in [('',4200),('angle/',800),('label/',800),('holdout/',400)]:
    assert len(np.load(folder+'scenes.npz')['image'])==len(rows(folder+'results.csv'))==len(rows(folder+'boxes.csv'))==n
assert len(set(i['text'] for i in r))==100
for loc,expected in zip(['TL','TR','BL','BR','C'],[[25,23,0,0],[98,88,10,0],[117,100,0,0],[294,294,294,294],[293,294,293,294]]):
    actual=[sum(int(i[k]) for i in r if i['zone']==loc and i['defect']==color) for k in ['cv_box','cv'] for color in ['white','black']]
    assert actual==expected
for version,expected in zip('235',[[97,94,98,100],[100,0,100,0],[97,0,98,0]]):
    actual=[sum(int(i[k]) for i in r if i['version']==version and i['zone']==z) for k,z in [('cv','-1'),('cv','0'),('cv','1'),('exact_corners','0')]]
    assert actual==expected
assert total(r,'cv_box yolo_box cv yolo_decode exact_corners wechat zxing wrong_yolo')==[2802,4200,2163,4000,4000,2400,2400,0]
assert total(rows('decoded.csv'),'wrong_cv wrong_wechat wrong_zx')==[0]*3
assert Counter((i['cv_box'],i['exact_corners']) for i in r if i['cv']=='0')=={('1','1'):441,('1','0'):198,('0','1'):1396,('0','0'):2}
ref=rows('refine.csv')
assert total(ref[800:],'full in_box')==[4000,4000]
for f,n in [('angle/',394),('label/',391)]:
    assert total(rows(f+'results.csv'),'cv yolo_box yolo_decode exact_corners')==[n,800,0,600]
    assert total(rows(f+'independent.csv'),'exact_zxing wrong_zxing')==[600,0]
    assert total(ref[:800] if f=='angle/' else rows(f+'refine.csv'),'full in_box')==[600 if f=='angle/' else 0,600]
h=rows('holdout/results.csv')
assert total(h,'zxing refined cascade wrong_cascade reserve')==[300,400,400,0,100]
assert len(set(i['text'] for i in rows('holdout/index.csv')) | set(i['text'] for i in r))==200
# Таблица III и разбор всех отказов после обнаружения.
marker = [x for x in r if x['zone'] in ('TL','TR','BL')]
other = [x for x in r if x['zone'] not in ('TL','TR','BL')]
methods = 'cv yolo_decode exact_corners wechat zxing'
assert len(marker)==1800 and total(marker,methods)==[10,1800,1800,0,0]
assert len(other)==2400 and total(other,methods)==[2153,2200,2200,2400,2400]
assert all(x['cv']<=x['yolo_decode']==x['exact_corners'] for x in r)
assert all(x['wechat']==x['zxing'] for x in r)
failed = [x for x in r if x['cv_box']=='1' and x['cv']=='0']
assert len(failed)==639
assert sum(x['zone'] in ('TL','TR','BL') and x['exact_corners']=='1' for x in failed)==441
assert sum(x['zone']=='0' and x['version'] in ('3','5') and x['exact_corners']=='0'
           and x['zxing']=='1' for x in failed)==198
# Таблица IX. Сопряжённые результаты на одних и тех же этикетках.
paired=Counter()
for z,b in zip(rows('label/independent.csv'),rows('label/refine.csv'),strict=True):
    assert (z['row'],z['angle'])==(b['row'],b['angle'])
    paired[(z['exact_zxing'],b['in_box'],b['zone'])]+=1
assert paired==Counter({('1','1','none'):200,('1','1','C'):200,('0','1','TL'):200,('1','0','0'):200})
assert all(x['reserve']==str(int(x['condition']=='black_TL')) for x in h)

# Контроль девяти пар из раздела IV.C.
paired9={(x['id'],x['version'])for x in r if x['zone']=='C' and x['defect']=='white' and x['changed']=='9'}
assert len(paired9)==len({k[0] for k in paired9})==9
for x in r:
    if (x['id'],x['version']) in paired9 and x['zone'] in ['C','TL','TR','BL']:
        assert x['changed']==('9' if x['defect']=='white' else '16')
        assert int(x['cv'])==int(x['zone']=='C')
# Таблица II. Сопоставляем новый опыт и исходную серию.
stripes=rows('maps/stripe.csv')
assert len(stripes)==len({(t['id'],t['version'])for t in stripes})==300
for v,count,clean in [('2',[97,94,98],13),('3',[100,0,100],17),('5',[97,0,98],25)]:
    rr=[t for t in stripes if t['version']==v]
    assert len(rr)==100
    for t in rr:
        assert [int(t[k])for k in ['clean_transitions','stripe_transitions']]==[clean,clean-2]
        assert t['stripe']==t['only_cell']==str(int(v=='2'))
        assert t['clean']==t['restored_cell']=='1'
        est=round((int(t['stripe_transitions'])-1)/4-1)
        assert est==int(v)-int(v)%2
    assert [sum(int(t['cv']) for t in r if t['version']==v and t['defect']=='stripe' and t['zone']==z) for z in ['-1','0','1']]==count
# Таблицы VI и VII и рис. 4. Не требуются ни веса, ни повторная обработка.
import runpy
runpy.run_path('maps/verify_maps.py')
with open('maps/measurements.csv',encoding='utf-8-sig') as fp: m=list(csv.DictReader(fp))
assert sum(int(t['cv'])for t in m)==5254
assert all(t['yolo_box']=='1' for t in m)
for name,exp in [('yolo_decode',(6259,1059,54)),('zxing',(5808,719,165)),('wechat',(6232,996,18))]:
    assert (sum(t[name]=='1' for t in m),sum(t[name]=='1' and t['cv']=='0' for t in m),sum(t[name]=='0' and t['cv']=='1' for t in m))==exp
assert all(max(int(t['col']),int(t['row']))==9 for t in m if t['yolo_decode']=='0' and t['cv']=='1')
with open('maps/controls.csv',encoding='utf-8-sig') as fp: c=list(csv.DictReader(fp))
for row,count in [('4',87),('5',0),('7',0),('9',0),('10',87)]:
    q=[t for t in c if (t['col'],t['row'],t['shape'])==('15',row,'5x5')]
    assert len(q)==87 and sum(int(t['cv']) for t in q)==count
print('OK. Основной набор, карты, проверка линий и полоса согласованы с журналами.')
