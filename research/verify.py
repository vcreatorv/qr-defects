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
print('OK. 6200 кадров, 200 сообщений. Таблицы I–VI согласованы с журналами.')
