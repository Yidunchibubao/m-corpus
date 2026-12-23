"""Matched time-marked comitative frames in a D94-derived background."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
sys.path[:0]=[str(HOME.parent),str(HOME.parent/'position')]
import materials as mat
mat.WORDS=mat.WORDS+['along','with']
import train_position as old
from train_position import *
from collections import Counter,defaultdict
from assess import checked,metrics,group,agg,table
NEW='roll rock swing bounce'.split()
SHIFT=dict(zip(NEW,DEV))
GROUPS={'dev':NEW,'held':H,'target':T}
FOCUS=F+NEW
m.F=net.F=FOCUS
m.LEAK=net.LEAK=re.compile(LEAK.pattern+'|roll|rock|swing|swung|bounc')
RUNS=[1223,1289,1361,1427,1493,1559]
DATASET=HOME/'dev'
net.DATA=DATASET
def label(s,r):
    rng=random.Random(s+56121)
    labels={}
    for ws in GROUPS.values():
        early=set(rng.sample(ws,len(ws)//2))
        for w in ws:labels[w]='early' if (w in early)==(r=='A') else 'late'
    return labels
def joint(q,cond):
    a,b,u,w,k,ad=q
    assert k=='joint' and ad in TIMES
    if cond=='early':return f'{a} {u} {w} {ad} along with {b}.'
    assert cond=='late'
    return f'{a} along with {b} {u} {w} {ad}.'
def prepare():
    assert not any((HOME/r/'base').exists() for r in REPS)
    DATASET.mkdir(exist_ok=True)
    (HOME/'test').mkdir(exist_ok=True)
    p=SHARED/'background.jsonl'
    assert sha(p)==read(SHARED/'manifest.json')['sha']
    items=read(SHARED/'tests.json')
    probes=[]
    for w in NEW:
        for tag,a,b,u in TEST:
            dt,cm=item(w,a,b,u,'direct')
            mt,cm2=item(w,a,b,u,'make')
            jt,jm=item(w,a,b,u,'joint')
            assert cm==cm2 and cm[:-1]==jm[:-1]
            probes.append(dict(word=w,group='dev',test=tag,cm=cm,jm=jm,direct=dt,make=mt,joint=jt))
        for b,u in SOLO:
            t,sm=item(w,None,b,u,'solo')
            probes.append(dict(word=w,group='dev',test='S',sm=sm,solo=t))
    probes.extend(r for r in items if r['group'] in ['direct','make'])
    dump(DATASET/'tests.json',probes)
    dump(HOME/'test'/'tests.json',[r for r in items if r['group'] in ['held','target']])
    dump(DATASET/'vocab.json',dict(surface=net.SURFACE,semantic=net.SEM))
    rows=[];by=defaultdict(list);n=Counter()
    for line in p.read_text(encoding='utf8').splitlines():
        i,t,q=json.loads(line)
        if q:
            if q[3] in SHIFT:
                t=re.sub(r'\b'+q[3]+r'\b',SHIFT[q[3]],t)
                q[3]=SHIFT[q[3]]
            assert q[3] not in FOCUS
            if q[4]=='joint' and len(q)==6:by[q[3],q[5]].append(len(rows))
            n[q[4] if q[4]!='cause' else 'make' if ' make ' in t else 'direct']+=1
        else:
            if m.LEAK.search(t):
                n['filtered']+=1
                continue
            n['natural']+=1;n['natural_words']+=len(t.split())
        rows.append([i,t,q])
    rng=random.Random(487)
    for key,idx in sorted(by.items()):
        assert len(idx)==64,(key,len(idx))
        rng.shuffle(idx)
        for j,k in enumerate(idx):
            cond='early' if j<32 else 'late'
            rows[k][1]=joint(rows[k][2],cond)
            n[cond]+=1
    out=DATASET/'background.jsonl'
    with out.open('w',encoding='utf8') as f:
        for row in rows:
            assert not m.LEAK.search(row[1]),row
            f.write(json.dumps(row)+'\n')
    assert n['direct']==11648 and n['make']==768
    dump(DATASET/'manifest.json',dict(**n,source=sha(p),sha=sha(out),plan=sha(HOME/'PLAN.md')))
    print(n,flush=True)
def events(seq,s,r):
    # Use exactly half of the single and joint trials for time-marked frames.
    src=tr.events(seq,s)
    by=defaultdict(list);rng=random.Random(7162+s)
    labels=label(s,r)
    for j,rs in src.items():
        _,b,u,w,k=rs[0][1]
        by[(b,u) if k=='single' else 'joint'].append(j)
    sel=[rng.choice(ids) for key,ids in by.items() if key!='joint']
    assert len(sel)==16
    for ids in (sel,rng.sample(by['joint'],32)):
        rng.shuffle(ids)
        for j,idx in enumerate(ids):
            ad=TIMES[j%4]
            for row in src[idx]:
                t,q=row
                q.append(ad)
                row[0]=joint(q,labels[q[3]]) if q[4]=='joint' else t[:-1]+' '+ad+'.'
    return src
def fit(bg,s,r):
    p=HOME/r/'base'/str(s)
    if (p/'done.json').exists():return
    p.mkdir(parents=True,exist_ok=True)
    seq=net.schedule(bg,s)
    history=events(seq,s,r)
    dump(p/'observed.json',history)
    dump(p/'labels.json',label(s,r))
    net.cool(76)
    obj,opt,sc=net.setup(s);losses=[]
    print('START',s,r,len(seq),time.asctime(),flush=True)
    for i,(sz,rs) in enumerate(seq):
        if i%200==199:net.cool()
        if i in history:
            sz=max(sz,48)
            rs=rs+[net.encode(*row) for row in history[i]]
        rate=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(seq))))
        losses.append(net.update(obj,opt,sc,*net.batch(rs,sz),rate))
        if i==max(history):
            net.evaluate(obj,p,0)
            torch.save(obj.state_dict(),p/'immediate.pt')
    net.evaluate(obj,p,128)
    ck=p/'delayed.pt'
    torch.save(obj.state_dict(),ck)
    loss=float(torch.stack(losses).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==len(seq)==max(history)+129
    dump(p/'done.json',dict(seed=s,rep=r,steps=len(seq),parameters=sum(v.numel() for v in obj.parameters()),
        loss=loss,history=sha(p/'observed.json'),background=sha(DATASET/'background.jsonl'),model=sha(ck),immediate=sha(p/'immediate.pt')))
    print('DONE',s,r,time.asctime(),flush=True)
def train():
    bg=net.background()
    for s,r in itertools.product(RUNS,REPS):fit(bg,s,r)
if __name__=='__main__':
    for op in sys.argv[1:]:{'prepare':prepare,'train':train}[op]()
