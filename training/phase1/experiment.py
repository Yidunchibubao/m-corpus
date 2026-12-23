"""Study 1. Run from the phase1 folder. A completed run can be resumed without overwriting."""
from design import *
import time,math,random,csv,statistics
with cwd():
    import train as tr
from net import torch,setup,step
SEEDS=[131,167,211]
MODES=['M','ID','Text']
ARMS='UBPE'
def assign(version):
    return {w:ARMS[(i+version)%4] for i,w in enumerate(words[:4])}
realprefix=tr.prefix
def set_mode(mode):
    def condition(m):
        if not m or mode=='Text':return [136]
        full=realprefix(m)
        if mode=='M':return full
        return [n if n>=144 or n==136 else 137 for n in full]
    tr.prefix=condition
def prepare():
    buckets={}
    inv=json.loads((BASE/'data/inventory.json').read_text())
    assert hashlib.sha256((BASE/'data/background.jsonl').read_bytes()).hexdigest()==inv['background_sha']
    # Bucket on full lengths in every condition, even when the actual prefix is shorter.
    for i,t,m in read(BASE/'data/background.jsonl'):
        size=math.ceil((len(realprefix(m))+len(t))/16)*16
        buckets.setdefault(size,[]).append((t,m))
    return buckets
def schedule(bg,seed):
    rng=random.Random(seed)
    plan=[]
    for sz,rs in bg.items():
        copy=rs.copy()
        rng.shuffle(copy)
        n=4096//sz
        plan.extend((sz,copy[i:i+n]) for i in range(0,len(copy),n))
    rng.shuffle(plan)
    assert len(plan)==2495
    choices=[i for i,(size,_) in enumerate(plan) if 64<=size<=96]
    extra={}
    rng=random.Random(seed+801)
    for k,part in enumerate(['base','base','additional']):
        order=rng.sample(range(16),16)
        for j,ix in enumerate(order):
            frac=(16*k+j+.5)/32 if k<2 else (j+.5)/16
            index=choices[round(frac*(len(choices)-1))]
            assert index not in extra
            extra[index]=(part,ix)
    return plan,extra
def inject(critical,treatment,part,ix):
    for w in words:
        arm=treatment.get(w,'B')
        if arm=='U' or (part=='additional' and arm=='B'):continue
        p=(part=='additional' and arm=='P')
        r=critical[w][ix]
        yield w,'PL' if p else 'SG',r['pl' if p else 'sg'],r['pm' if p else 'm']
def run(seed,mode,v,plan,extra,critical):
    home=ROOT/'runs'/f'{mode}_{seed}_{v}'
    if (home/'done.json').exists():return
    home.mkdir(exist_ok=True,parents=True)
    treatment=assign(v)
    schedule_log=[]
    for i,(part,j) in sorted(extra.items()):
        for w,n,t,m in inject(critical,treatment,part,j):
            assert w+'s.' not in t
            assert m[2][-1]==['obj',w,n]
            schedule_log.append([i,j,w,n,t,m])
    for w in words:
        counts=[sum(r[2]==w and r[3]==n for r in schedule_log) for n in ['SG','PL']]
        assert counts=={'B':[32,0],'E':[48,0],'P':[32,16],'U':[0,0]}[treatment.get(w,'B')]
    (home/'history.json').write_text(json.dumps(schedule_log))
    tr.cool(73)
    torch.manual_seed(seed)
    model,opt,scaler=setup(max(tr.codes.values())+1)
    losses=[];temps=[];skipped=0
    start=time.time()
    print('START',home.name,time.asctime(),flush=True)
    for i,(size,base) in enumerate(plan):
        if i%200==199:tr.cool(79)
        x,y=base
        if i in extra:
            append=[tr.encode(t,m) for _,_,t,m in inject(critical,treatment,*extra[i])]
            u,z=tr.batch(append,size)
            x=torch.cat((x,u));y=torch.cat((y,z))
        opt.param_groups[0]['lr']=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(plan))))
        old=scaler.get_scale()
        loss=step(model,opt,scaler,x,y)
        if scaler.get_scale()<old:
            skipped+=1
            if i in extra:raise RuntimeError('skipped critical example')
        losses.append(loss)
        if i+1 in (1248,len(plan)):
            tr.evaluate(model,seed,i+1,i+1,home)
    meanloss=float(torch.stack(losses).mean())
    assert math.isfinite(meanloss) and skipped==0
    torch.save(model.state_dict(),home/'end.pt')
    info=dict(mode=mode,seed=seed,version=v,arms=treatment,seconds=time.time()-start,
              steps=len(plan),skipped=skipped,meanloss=meanloss,peakMB=torch.cuda.max_memory_allocated()/2**20)
    (home/'done.json').write_text(json.dumps(info,indent=1))
    print('END',home.name,round(info['seconds'],2),flush=True)
def launch():
    assert json.loads((ROOT/'validation.json').read_text())['passed']
    critical,tr.tests=make('main')
    bg=prepare()
    for seed in SEEDS:
        plan,extra=schedule(bg,seed)
        for mode in MODES:
            if all((ROOT/'runs'/f'{mode}_{seed}_{v}/done.json').exists() for v in range(4)):continue
            set_mode(mode)
            dat=[(sz,tr.batch([tr.encode(t,m) for t,m in rows],sz)) for sz,rows in plan]
            for v in range(4):run(seed,mode,v,dat,extra,critical)
            del dat
if __name__=='__main__':launch()
