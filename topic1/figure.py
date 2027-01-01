"""Generate one vector figure from the recorded in-training ranges and wall times."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

folder = Path(__file__).resolve().parent
def table(name):
    with (folder/'tables'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

ranges = {r['range']:r for r in table('ranges')}
paired = [r for r in table('timing') if r['first']=='6']
k, v = 'kernel4_ms', 'V4_ms'
c = Canvas(str(folder/'Topic1_Profile.pdf'),pagesize=(960,540),invariant=True)
c.setTitle('DD2360 | GPT-2 training profile on Tesla T4')
navy, teal, gray, blue, light, linecol = map(HexColor,
    ['#122D44','#007264','#435D71','#406B92','#EDF6F4','#CBD9E3'])

def txt(x,y,s,size=14,color=navy,b=False,right=False):
    c.setFillColor(color)
    c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
    (c.drawRightString if right else c.drawString)(x,y,s)

def box(x,y,w,h,col):
    c.setFillColor(col)
    c.rect(x,y,w,h,stroke=0,fill=1)

def val(row,key):
    return float(ranges[row][key])

ratio = val('linear',k)/val('linear',v)
txt(36,506,'DD2360    /    TOPIC 1                                       GPT-2 124M    /    TINY SHAKESPEARE',12,teal,True)
txt(924,506,'COLAB    /    TESLA T4',12,teal,True,True)
txt(36,461,f'Faster projections left backward at {val("backward","V4_pct"):.0f}% of the GPU step',30,navy,True)
txt(36,431,'Nsight Systems   /   Mean projected GPU time in ms per update   /   Updates 6-10, same workload',15,gray)
box(36,411,888,1,linecol)
txt(36,376,'Forward projections',18,navy,True)
for x,name,color in [(280,'FP32 kernel4',blue),(420,'WMMA V4 incl. casts',teal)]:
    box(x,376,12,12,color)
    txt(x+18,377,name,13,color,True)
for i,(site,name) in enumerate([('head','Vocabulary'),('up','MLP up'),('down','MLP down'),('qkv','QKV'),('proj','Attention out')]):
    y=333-50*i
    txt(36,y-2,name,15,navy,True)
    txt(153,y-2,str(ranges[site]['calls_per_update'])+'x',13,gray,False,True)
    for key,dy,color in [(k,5,blue),(v,-13,teal)]:
        x=175
        value=val(site,key)
        box(x,y+dy,3.8*value,12,color)
        txt(x+3.8*value+8,y+dy+1,f'{value:.2f}',13,color,True)
box(594,104,330,293,light)
txt(613,369,'All 49 projections',17,navy,True)
txt(613,333,f'{val("linear",k):.2f} to {val("linear",v):.2f} ms',23,teal,True)
txt(613,308,f'{ratio:.2f}x faster including 98 casts per update',14,gray)
box(613,286,292,1,linecol)
txt(613,259,'Share of projected update',16,navy,True)
txt(819,232,'FP32',13,blue,True,True)
txt(901,232,'V4',13,teal,True,True)
for j,(site,name) in enumerate([('linear','Projections'),('backward','Backward')]):
    y=205-j*26
    txt(613,y,name,15)
    txt(819,y,f'{val(site,"kernel4_pct"):.1f}%',15,blue,True,True)
    txt(901,y,f'{val(site,"V4_pct"):.1f}%',15,teal,True,True)
txt(613,150,'Backward time varied across runs.',13,gray)
txt(613,130,'Its implementation stayed unchanged.',13,gray)
box(36,88,888,1,linecol)
txt(36,57,'Unprofiled training throughput',17,navy,True)
r=paired[-1]
txt(324,57,f'{float(r["kernel4_tokens_s"]):,.0f} to {float(r["V4_tokens_s"]):,.0f} tokens/s  (+{float(r["gain_pct"]):.2f}%)',17,teal,True)
txt(36,28,'Separate wall timers, updates 6-20. Two runs per backend in ABBA order. These figures apply to the T4 only.',13,gray)
c.save()
