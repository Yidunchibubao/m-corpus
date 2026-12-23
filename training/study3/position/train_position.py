"""Paired position manipulation. The two runs share the entire D94-derived background."""
from pathlib import Path
import sys
LOC=Path(__file__).resolve().parent
sys.path.insert(0,str(LOC.parent/'ratio'))
import trial as tr
from trial import *
import copy
ORIG=tr.HERE/'D94'
SHARED=LOC/'data'
TIMES=['today','tonight','tomorrow','later']
for i,x in enumerate(TIMES):
    assert x not in net.SEM and x not in net.SURFACE
    net.SEM[x]=net.OUT+7+i
assert len(set(net.SEM.values()))==len(net.SEM)
assert max(net.SEM.values())<net.SIZE
PANELS={'dev':DEV,'held':H,'target':T}
REPS=['A','B']
def arrange(pair,adv,position):
    t,q=pair
    assert t.endswith('.') and len(q)==5
    if adv is None:return [t,q]
    assert adv in TIMES and position in ['front','post']
    return [adv+' '+t if position=='front' else t[:-1]+' '+adv+'.',q+[adv]]
def assignments(seed,rep):
    rng=random.Random(78123+seed)
    labels={}
    for ws in PANELS.values():
        post=rng.sample(ws,len(ws)//2)
        for w in ws:labels[w]='post' if (w in post)==(rep=='A') else 'front'
    return labels
def assign_bg(rows):
    groups=collections.defaultdict(list)
    for j,(i,t,q) in enumerate(rows):
        if q:
            form=q[-1] if q[-1]!='cause' else 'make' if ' make ' in t else 'direct'
            groups[q[3],form].append(j)
    rng=random.Random(10439)
    for key,ids in sorted(groups.items()):
        assert len(ids)%8==0
        rng.shuffle(ids)
        for k,j in enumerate(ids[:len(ids)//2]):
            i,t,q=rows[j]
            adv=TIMES[k%4]
            pos='front' if (k//4+k%4)%2==0 else 'post'
            rows[j]=[i,*arrange([t,q],adv,pos)]
    return rows
def prepare():
    assert not any((LOC/r/'base').exists() for r in REPS)
    SHARED.mkdir(exist_ok=True)
    p=ORIG/'dev'/'background.jsonl'
    assert sha(p)==read(ORIG/'dev'/'manifest.json')['sha']
    rows=assign_bg([json.loads(x) for x in p.read_text(encoding='utf8').splitlines()])
    out=SHARED/'background.jsonl'
    n=collections.Counter()
    with out.open('w',encoding='utf8') as f:
        for i,t,q in rows:
            if q:
                n['controlled']+=1
                if len(q)==6:n['front' if t.startswith(q[-1]+' ') else 'post']+=1
                assert len(net.encode(t,q)[0])<=32
            else:n['natural']+=1
            f.write(json.dumps([i,t,q])+'\n')
    dump(SHARED/'manifest.json',dict(**n,plan=sha(LOC/'PLAN.md'),source=sha(p),sha=sha(out)))
    dump(SHARED/'tests.json',read(ORIG/'dev'/'tests.json')+read(ORIG/'test'/'tests.json'))
    dump(SHARED/'vocab.json',dict(surface=net.SURFACE,semantic=net.SEM))
    print('Background',n,flush=True)
def events_for(seq,seed,rep):
    base=tr.events(seq,seed)
    labels=assignments(seed,rep)
    rng=random.Random(7162+seed)
    # Split both event types in half. For single events use each frame once with time.
    by=collections.defaultdict(list)
    for j,rs in base.items():
        _,b,u,w,k=rs[0][1]
        by[(b,u) if k=='single' else 'joint'].append(j)
    sel=[rng.choice(ids) for key,ids in by.items() if key!='joint']
    assert len(sel)==16
    for indexes in (sel,rng.sample(by['joint'],32)):
        rng.shuffle(indexes)
        for j,idx in enumerate(indexes):
            base[idx]=[arrange(row,TIMES[j%4],labels[row[1][3]]) for row in base[idx]]
    return base
def base(bg,seed,rep):
    folder=LOC/rep/'base'/str(seed)
    if (folder/'done.json').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    seq=net.schedule(bg,seed)
    inject=events_for(seq,seed,rep)
    dump(folder/'observed.json',inject)
    dump(folder/'labels.json',assignments(seed,rep))
    net.cool(76)
    obj,opt,sc=net.setup(seed)
    ls=[]
    print('START',rep,seed,len(seq),time.asctime(),flush=True)
    for i,(sz,rs) in enumerate(seq):
        if i%200==199:net.cool()
        if i in inject:
            sz=max(sz,32)
            rs=rs+[net.encode(*r) for r in inject[i]]
        rate=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(seq))))
        ls.append(net.update(obj,opt,sc,*net.batch(rs,sz),rate))
        if i==max(inject):
            net.evaluate(obj,folder,0)
            torch.save(obj.state_dict(),folder/'immediate.pt')
    net.evaluate(obj,folder,128)
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==len(ls)==max(inject)+129
    ck=folder/'origin.pt'
    torch.save((obj.state_dict(),opt.state_dict(),sc.state_dict()),ck)
    dump(folder/'done.json',dict(seed=seed,rep=rep,steps=len(ls),parameters=sum(v.numel() for v in obj.parameters()),
        loss=loss,history=sha(folder/'observed.json'),background=sha(SHARED/'background.jsonl'),origin=sha(ck)))
    print('DONE',rep,seed,time.asctime(),flush=True)
def train():
    net.DATA=SHARED
    bg=net.background()
    for s,rep in itertools.product(SEEDS,REPS):base(bg,s,rep)
if __name__=='__main__':
    for arg in sys.argv[1:]:{'prepare':prepare,'train':train}[arg]()
