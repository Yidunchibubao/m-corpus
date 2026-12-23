from pathlib import Path
import sys, itertools, csv, json, random, hashlib, time, math
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase1'))
from experiment import tr, schedule, prepare, realprefix, setup, torch, step, make, words, pmap
SEEDS=(307,359,419)
MODES=('M','Shuffled')
DOSES=(16,32,64,128)
CRIT,tr.tests=make('main')
def put(path,d):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(d,indent=1))
    temp.replace(path)
def digest(content):
    return hashlib.sha256(json.dumps(content,separators=(',',':')).encode()).hexdigest()
def scramble(plan,seed,mode):
    # Keep role and argument identity in place. Exact random permutation within each role.
    rng=random.Random(seed)
    byrole={'subj':[],'obj':[]}
    for _,rs in plan:
        for t,m in rs:
            if m:
                for r,w,n in m[2]:byrole[r].append(n)
    dest={}
    stats={}
    for r,src in byrole.items():
        v=src[:]
        if mode=='Shuffled':rng.shuffle(v)
        assert src.count('PL')==v.count('PL')
        stats[r]=dict(total=len(src),plural=src.count('PL'),changed=sum(a!=b for a,b in zip(src,v)),hash=digest(v))
        dest[r]=iter(v)
    def change(m):
        if not m:return m
        return [m[0],m[1],[[r,w,next(dest[r])] for r,w,n in m[2]]]
    return [(sz,[(t,change(m)) for t,m in rows]) for sz,rows in plan],stats
def initial_plan(bg,seed,mode):
    plan,events=schedule(bg,seed)
    rows=[];log=[]
    for i,(size,batch) in enumerate(plan):
        if i in events and events[i][0]=='base':
            j=events[i][1]
            batch=batch+[(CRIT[w][j]['sg'],CRIT[w][j]['m']) for w in words]
            log.append([i,j])
        rows.append((size,batch))
    assert len(log)==32
    data,stats=scramble(rows,seed+10000,mode)
    for i,j in log:
        assert [m[2][-1][1] for t,m in data[i][1][-8:]]==words
    stats['schedule']=[[i,j,[m[2][-1][2] for t,m in data[i][1][-8:]]] for i,j in log]
    return data,stats
def one(model,opt,scaler,x,y,rate):
    opt.param_groups[0]['lr']=rate
    old=scaler.get_scale()
    l=step(model,opt,scaler,x,y)
    if scaler.get_scale()<old: raise RuntimeError("AMP skipped update")
    return l
def validate(rows):
    assert all(len(x)<=s for s,batch in rows for x,y in [tr.encode(*r) for r in batch])
def base(bg,seed,mode):
    out=HERE/'base'/f'{mode}_{seed}'
    if (out/'done.json').exists():return
    out.mkdir(parents=True,exist_ok=True)
    rows,stats=initial_plan(bg,seed,mode)
    tr.cool(72)
    torch.manual_seed(seed)
    net,opt,scale=setup(max(tr.codes.values())+1)
    start=time.monotonic()
    print('BASE',mode,seed,time.asctime(),flush=True)
    ls=[]
    for i,(size,examples) in enumerate(rows):
        if i%200==199:tr.cool(79)
        x,y=tr.batch([tr.encode(t,m) for t,m in examples],size)
        rate=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(rows))))
        ls.append(one(net,opt,scale,x,y,rate))
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss)
    tr.evaluate(net,seed,0,len(rows),out)
    torch.save((net.state_dict(),opt.state_dict(),scale.state_dict()),out/'origin.pt')
    put(out/'done.json',dict(seed=seed,mode=mode,loss=loss,steps=len(rows),seconds=time.monotonic()-start,**stats))
    print('SAVED',out.name,flush=True)
if __name__=='__main__':
    bg=prepare()
    for seed in SEEDS:
        for mode in MODES:base(bg,seed,mode)
