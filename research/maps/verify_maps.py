"""Проверка результатов без установки OpenCV и PyTorch. Python 3.12."""
import csv,collections,json,re
from pathlib import Path
D=Path(__file__).resolve().parent
def records(name):
    with (D/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
r=records('measurements.csv')
p=records('positions.csv')
c=records('controls.csv')
html=(D/'QR-explorer.html').read_text(encoding='utf-8')
data=json.loads(re.search(r'const D=(\{.*?\});\n',html)[1])
assert len(r)==7500 and len(p)==625 and len(c)==870
unique={t['id'] for t in r}; reserved={t['id'] for t in c}
assert len(unique)==12 and len(reserved)==87 and not unique&reserved
assert set(data['ids'])==unique and len(data['qr'])==12
def loc(q):return int(q['col']),int(q['row'])
g=collections.defaultdict(dict)
for t in r:
    assert t['id'] not in g[loc(t)]
    g[loc(t)][t['id']]=t
    assert int(t['cv_box'])==(float(t['iou_cv'])>=.5)
    assert int(t['yolo_box'])==(float(t['iou_yolo'])>=.5 and float(t['confidence'])>=.5)
assert set(g)=={(i,j)for i in range(3,28) for j in range(3,28)}
assert set(g)=={loc(t) for t in p}
for t in p:
    (i,j)=loc(t)
    a=g[i,j]
    assert set(a)==unique and int(t['n'])==12 and int(t['changed_sum'])==sum(int(q['changed']) for q in a.values())
    for k in data['order']:
        assert data['counts'][k][j-3][i-3]==int(t[k])==sum(q[k]=='1' for q in a.values())
        for z,key in enumerate(data['ids']):
            assert data['results'][k][z][(j-3)*25+i-3]=={'1':'1','0':'0','-1':'x'}[a[key][k]]
    for z,key in enumerate(data['ids']):
        qr=data['qr'][z];assert len(qr)==29*29
        assert int(a[key]['changed'])==sum(qr[y*29+x]=='1' for x in range(i-3,i+2) for y in range(j-3,j+2))
print('Проверены 625 позиций и 7500 строк журнала, все значения и примеры в HTML согласованы.')
for k in data['order']:
    print(k,'успех',sum(a[k]=='1' for a in r),'из 7500, неверные непустые',sum(a[k]=='-1' for a in r))
assert len({(t['id'],t['shape'],loc(t)) for t in c})==870
for sh in ['5x1','1x5']:
    part=[t for t in c if t['shape']==sh]
    assert len(part)==87 and {t['id'] for t in part}==reserved
    assert all(t['cv_box']==t['wechat']==t['zxing']=='1' and t['changed']=='3' and
               t['cv']==t['exact_corners']==str(int(sh=='1x5')) for t in part)
print('Независимая от карт подгруппа – 87 исходных кодов, 10 условий на код. Контроль выполнен.')
