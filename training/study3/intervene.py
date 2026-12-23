from model import *
from assess import base_report
import copy
from itertools import combinations
ARMS=['P','E','J','B']
def design(seed,v,swap):
    roles={w:ARMS[(i+v)%4] for i,w in enumerate(T)}
    roles.update({w:'H' for w in H})
    if swap:roles={w:'X' if k=='P' else k for w,k in roles.items()}
    sets=[s for s in combinations(range(16),8) if all(sorted(collections.Counter(TRAIN[i][d] for i in s).values())==[2]*4 for d in range(3))]
    flips=random.Random(seed+11000+v*101).choice(sets)
    order=random.Random(seed+13000).sample(range(16),16)
    events={}
    for i in range(32):
        shared=i%2==1
        f=order[(i//2+8*shared)%16]
        rows=[]
        for w in F:
            arm=roles[w]
            if not shared and arm in ('B','H'):continue
            k='joint' if shared or arm=='J' else ('solo' if arm=='E' else 'make')
            t,m=item(w,*TRAIN[f],k)
            if arm=='X' and f in flips:m[-1]='cause' if k=='joint' else 'joint'
            rows.append(dict(frame=f,word=w,text=t,m=m))
        events[(i+1)*8]=rows
    return roles,events
def train(seed,v,swap,src,data,ok):
    mode='local' if swap else 'aligned'
    p=ROOT/'runs'/f'{seed}_{v}_{mode}'
    if (p/'done.json').exists():return
    p.mkdir(exist_ok=True,parents=True)
    roles,events=design(seed,v,swap)
    dump(p/'observed.json',events)
    cool(78);net,opt,sc=setup(seed)
    net.load_state_dict(src[0]);opt.load_state_dict(copy.deepcopy(src[1]));sc.load_state_dict(copy.deepcopy(src[2]))
    start=int(next(iter(opt.state.values()))['step'])
    assert start==read(ROOT/'base'/str(seed)/'done.json')['steps']
    ls=[];counts=[]
    for i,(n,(x,y)) in enumerate(data,1):
        if i%160==0:cool()
        if i in events:
            extras=[encode(r['text'],r['m']) for r in events[i]]
            u,z=batch(extras,n)
            x=torch.cat((x,u));y=torch.cat((y,z))
            counts.append(sum(len(a) for a,b in extras))
        ls.append(update(net,opt,sc,x,y))
        if i in (256,384):
            evaluate(net,p,i-256)
            torch.save(net.state_dict(),p/f'delay{i-256}.pt')
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==start+384
    dump(p/'done.json',dict(seed=seed,v=v,mode=mode,roles=roles,baseline_pass=ok,steps=len(ls),
        history=sha(p/'observed.json'),loss=loss,bg_seed=seed+35000,counts=counts))
    print('DONE',p.name,time.asctime(),flush=True)
def main():
    ok=base_report()
    if not ok and '--diagnostic' not in sys.argv:raise RuntimeError('baseline failed, diagnostic only')
    assert read(DATA/'vocab.json')['surface']==SURFACE
    bg=background()
    for seed in SEEDS:
        src=torch.load(ROOT/'base'/str(seed)/'origin.pt',map_location='cpu',weights_only=True)
        data=[]
        for i,(n,rs) in enumerate(schedule(bg,seed+35000)[:384],1):
            if i%8==0 and i<=256:n=max(n,32)
            data.append((n,batch(rs,n)))
        for v in range(4):
            for swap in (False,True):train(seed,v,swap,src,data,ok)
        del src,data
if __name__=='__main__':main()
