"""Matched P vs X continuations for Study 2, after baseline review."""
from morph import *
from baseline import analyze
import copy
def assignment(v,local):
    out={w:'H' for w in HOLD}
    for words in [TARGET,DUAL]:
        for i,w in enumerate(words):out[w]=['X' if local else 'P','E','B1','B2'][(i+v)%4]
    return out
def history(seed,v,local):
    arms=assignment(v,local)
    order=random.Random(seed+10700).sample(range(16),16)
    rng=random.Random(seed+30100+v*1000)
    a,b=rng.sample(range(4),4),rng.sample(range(4),4)
    reverse={i for i in range(16) if (a[i//4]-b[i%4])%4<2}
    events={}
    for j in range(32):
        shared=j%2==1
        frame=order[(j//2+8*shared)%16]
        rs=[]
        for w in FOCUS:
            arm=arms[w]
            if not shared and arm not in ['P','X','E']:continue
            k='more' if not shared and arm in ['P','X'] else 'base'
            t,m=row(w,*TRAIN[frame],k,arm=='X' and frame in reverse)
            rs.append([frame,t,m])
        events[(j+1)*8]=rs
    return arms,events
def train(seed,v,local,source,plan,stage):
    mode='local' if local else 'aligned'
    dst=HOME/'runs'/f'{seed}_{v}_{mode}'
    if (dst/'done.json').exists():return
    dst.mkdir(exist_ok=True,parents=True)
    arms,events=history(seed,v,local)
    dump(dst/'observed.json',events)
    cool(78)
    torch.manual_seed(seed)
    net,opt,scale=setup_model()
    net.load_state_dict(source[0])
    opt.load_state_dict(copy.deepcopy(source[1]));scale.load_state_dict(copy.deepcopy(source[2]))
    start=int(next(iter(opt.state.values()))['step'])
    assert start==get(HOME/'base'/str(seed)/'done.json')['steps']
    ls=[]
    for i,(size,(x,y)) in enumerate(plan,1):
        if i%160==0:cool(79)
        if i in events:
            u,z=batch([enc(t,m) for j,t,m in events[i]],size)
            x=torch.cat((x,u));y=torch.cat((y,z))
        ls.append(update(net,opt,scale,x,y,.000245))
        if i in [256,384]:
            test_model(net,dst,i-256)
            torch.save(net.state_dict(),dst/f'delay{i-256}.pt')
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==start+384
    dump(dst/'done.json',dict(seed=seed,rotation=v,mode=mode,roles=arms,stage=stage,
        history_sha=sha(dst/'observed.json'),loss=loss,steps=len(ls),background_seed=seed+31500))
    print('DONE',dst.name,time.asctime(),flush=True)
def main():
    ok=analyze('morph')['passed']
    stage='planned_morph_pilot' if ok else 'diagnostic_only'
    if not ok and '--diagnostic' not in sys.argv:raise RuntimeError('Failed working baseline. Diagnostic mode only.')
    bg=build_bg()
    for seed in SEEDS:
        source=torch.load(HOME/'base'/str(seed)/'origin.pt',map_location='cpu',weights_only=True)
        data=[]
        for i,(sz,rs) in enumerate(schedule(bg,seed+31500)[:384],1):
            if i%8==0 and i<=256:sz=max(48,sz)
            data.append((sz,batch(rs,sz)))
        for v in range(4):
            for local in (False,True):train(seed,v,local,source,data,stage)
        del data,source
if __name__=='__main__':main()
