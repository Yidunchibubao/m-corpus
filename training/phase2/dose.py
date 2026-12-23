"""Paired extra exposures: no optimizer reset and no change to the replay texts."""
from common import *
import collections
def arms(v):
    return {w:['P','E','B1','B2'][(k+v)%4] for k,w in enumerate(words[:4])}
def replay(bg,seed,mode):
    plan,_=schedule(bg,seed+24000)
    plan=plan[:512]
    # Important: some short rows have too little room to append a complete test frame.
    # Right padding is extended equally for every condition. No cross-utterance attention.
    stream,stats=scramble(plan,seed+32000,mode)
    stats['raw_hash']=digest([[t for t,m in rows] for s,rows in plan])
    stats['steps']=len(plan)
    return [(max(64,s) if (i+1)%4==0 else s,rs) for i,(s,rs) in enumerate(stream)], stats
def make_extra(seed,mode,version,dose):
    assignment=arms(version)
    rng=random.Random(41000+seed); coin=random.Random(42000+seed)
    extra={}
    for cycle in range(dose//16):
        order=rng.sample(range(16),16)
        reverse= set(coin.sample(range(16),8)) if mode=='Shuffled' else set()
        for j,frame in enumerate(order):
            k=cycle*16+j+1
            it=k*(512//dose)
            assert it%4==0
            rec=[]
            for name in ('P','E'):
                w=next(w for w,a in assignment.items() if a==name)
                sample=CRIT[w][frame]
                t=sample['pl' if name=='P' else 'sg']
                m=sample['pm' if (name=='P')!=(j in reverse) else 'm']
                assert t.split()[-1]==(pmap[w] if name=='P' else w)+'.'
                assert m[2][-1][1]==w
                rec.append([name,w,k,frame,t,m])
            assert rec[0][4].rsplit(' ',1)[0]==rec[1][4].rsplit(' ',1)[0]
            assert sorted(r[-1][2][-1][-1] for r in rec)==['PL','SG']
            extra[it]=rec
    assert len(extra)==dose
    assert sum(rs[0][-1][2][-1][-1]=='PL' for rs in extra.values())==(dose if mode=='M' else dose//2)
    return extra

def fork(root,source,data,seed,mode,v,d):
    out=root/f'{mode}_{seed}_{v}_{d}'
    if (out/'done.json').exists():return
    out.mkdir(exist_ok=True,parents=True)
    extra=make_extra(seed,mode,v,d)
    put(out/'observed.json',extra)
    tr.cool(78)
    torch.manual_seed(seed)
    net,opt,scale=setup(max(tr.codes.values())+1)
    net.load_state_dict(source[0])
    # Each fork gets private optimizer moments (AdamW and scaler states).
    import copy
    opt.load_state_dict(copy.deepcopy(source[1]));scale.load_state_dict(copy.deepcopy(source[2]))
    assert int(next(iter(opt.state.values()))['step'])==2495
    start=time.monotonic()
    ls=[];n=0
    for i,(sz,(x,y)) in enumerate(data,1):
        if i%160==0:tr.cool(79)
        if i in extra:
            n+=1
            xx,yy=tr.batch([tr.encode(r[-2],r[-1]) for r in extra[i]],sz)
            x=torch.cat([x,xx]);y=torch.cat([y,yy])
        ls.append(one(net,opt,scale,x,y,.000245))
        if i in extra and ((d==128 and n in DOSES) or n==d):
            tr.evaluate(net,seed,n,2495+i,out)
    loss=float(torch.stack(ls).mean())
    assert n==d and math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==3007
    torch.save(net.state_dict(),out/'end.pt')
    put(out/'done.json',dict(seed=seed,mode=mode,v=v,dose=d,arms=arms(v),steps=512,loss=loss,
        seconds=time.monotonic()-start,history_hash=digest(extra),peakMB=torch.cuda.max_memory_allocated()/2**20))
    print('DONE',out.name,round(time.monotonic()-start,1),time.asctime(),flush=True)

def main():
    bg=prepare()
    root=HERE/'branches'
    root.mkdir(exist_ok=True)
    for seed in SEEDS:
        for mode in MODES:
            origin=HERE/'base'/f'{mode}_{seed}'
            assert (origin/'done.json').is_file()
            if all((root/f'{mode}_{seed}_{v}_{d}'/'done.json').exists() for v,d in itertools.product(range(4),DOSES)):continue
            source=torch.load(origin/'origin.pt',map_location='cpu',weights_only=True)
            stream,stats=replay(bg,seed,mode)
            put(root/f'{mode}_{seed}_replay.json',stats)
            data=[(s,tr.batch([tr.encode(*row) for row in rs],s)) for s,rs in stream]
            for d in DOSES:
                for v in range(4):fork(root,source,data,seed,mode,v,d)
            del source,stream,data
if __name__=='__main__':main()
