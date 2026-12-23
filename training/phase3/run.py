"""Matched continuation with interleaving, target-local tag control and retention."""
from pathlib import Path
import sys, random, math, copy, json, time
ROOT=Path(__file__).resolve().parent
PH2=ROOT.parent/'phase2'
sys.path.insert(0,str(PH2))
from common import (tr, setup, prepare, schedule, CRIT, words, torch, SEEDS,
                    one, digest, put, pmap)
from extract import leak
from dose import arms

def intervention(seed,v,noise):
    roles=arms(v)
    key=next(w for w,a in roles.items() if a=='P')
    # Randomly permuted row and column labels, then take two cyclic diagonals.
    rng=random.Random(81100+seed+v*1000)
    a,b=rng.sample(range(4),4),rng.sample(range(4),4)
    flip={i for i in range(16) if (a[i//4]+b[i%4])%4<2}
    assert all(sum(i in flip for i in range(16) if f(i)==k)==2
               for f in (lambda i:i//4,lambda i:i%4) for k in range(4))
    order=random.Random(seed+81200).sample(range(16),16)
    events={}
    for i in range(32):
        shared=i%2==1
        frame=order[(i//2 + (8 if shared else 0))%16]
        batch=[]
        for w,role in roles.items():
            if not shared and role.startswith('B'):continue
            ispl=not shared and role=='P'
            tagpl=ispl^(noise and w==key and frame in flip)
            sample=CRIT[w][frame]
            t=sample['pl' if ispl else 'sg']
            m=sample['pm' if tagpl else 'm']
            assert t.endswith(' '+(pmap[w] if ispl else w)+'.')
            assert m[2][-1]==['obj',w,'PL' if tagpl else 'SG']
            batch.append(dict(word=w,frame=frame,text=t,m=m,shared=shared))
        events[16*(i+1)]=batch
    if noise:roles[key]='X'
    return roles,events

def stream(bg,seed):
    sched,_=schedule(bg,seed+24000)
    raw=sched[:768]
    ref=json.loads((PH2/'branches'/f'M_{seed}_replay.json').read_text())
    assert digest([[t for t,m in rows] for s,rows in raw[:512]])==ref['raw_hash']
    assert not any(leak.search(t) for s,rs in raw for t,m in rs)
    labels=[digest(rs) for s,rs in raw]
    data=[]
    for i,(sz,rs) in enumerate(raw,1):
        if i%16==0 and i<=512:sz=max(64,sz)
        data.append((sz,tr.batch([tr.encode(*r) for r in rs],sz)))
    return data,labels

def run(seed,v,noise,source,data,labels):
    mode='local' if noise else 'aligned'
    dst=ROOT/'runs'/f'{seed}_{v}_{mode}'
    if (dst/'done.json').exists():return
    dst.mkdir(exist_ok=True,parents=True)
    roles,events=intervention(seed,v,noise)
    put(dst/'observed.json',events)
    tr.cool(78)
    torch.manual_seed(seed)
    model,opt,scale=setup(max(tr.codes.values())+1)
    model.load_state_dict(source[0])
    opt.load_state_dict(copy.deepcopy(source[1]))
    scale.load_state_dict(copy.deepcopy(source[2]))
    assert int(next(iter(opt.state.values()))['step'])==2495
    start=time.monotonic()
    print('START',dst.name,time.asctime(),flush=True)
    losses=[]
    for i,(sz,(x,y)) in enumerate(data,1):
        if i%160==0:tr.cool(79)
        if i in events:
            rows=[tr.encode(r['text'],r['m']) for r in events[i]]
            assert all(len(inp)<=sz for inp,tgt in rows)
            u,z=tr.batch(rows,sz)
            x=torch.cat((x,u));y=torch.cat((y,z))
        losses.append(one(model,opt,scale,x,y,.000245))
        if i in (512,576,768):
            tr.evaluate(model,seed,i-512,2495+i,dst)
            torch.save(model.state_dict(),dst/f'delay{i-512}.pt')
    loss=float(torch.stack(losses).mean())
    assert int(next(iter(opt.state.values()))['step'])==3263 and math.isfinite(loss)
    put(dst/'done.json',dict(seed=seed,v=v,mode=mode,roles=roles,bg=digest(labels),
        events=digest(events),loss=loss,steps=len(losses),elapsed=time.monotonic()-start))
    print('DONE',dst.name,round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    bg=prepare()
    for seed in SEEDS:
        if all((ROOT/'runs'/f'{seed}_{v}_{mode}'/'done.json').exists() for v in range(4) for mode in ('aligned','local')):continue
        source=torch.load(PH2/'base'/f'M_{seed}'/'origin.pt',map_location='cpu',weights_only=True)
        data,labels=stream(bg,seed)
        put(ROOT/f'background_{seed}.json',labels)
        for v in range(4):
            for noise in [False,True]:run(seed,v,noise,source,data,labels)
        del data,source
