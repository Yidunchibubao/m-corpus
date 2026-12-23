"""Exploratory low dose. Original checkpoints and principal records stay frozen."""
from intervene import *
def low():
    bg=build_bg()
    for seed in SEEDS:
        source=torch.load(HOME/'base'/str(seed)/'origin.pt',map_location='cpu',weights_only=True)
        data=[]
        for i,(sz,rs) in enumerate(schedule(bg,seed+31500)[:192],1):
            if i%8==0 and i<=64:sz=max(48,sz)
            data.append((sz,batch(rs,sz)))
        for v in range(4):
            p=HOME/'runs'/f'{seed}_{v}_aligned'
            ref=get(p/'observed.json')
            rng=random.Random(seed+96000+v*100)
            flip=set(rng.sample([8,24,40,56],2)+rng.sample([16,32,48,64],2))
            for local in [False,True]:
                mode='local' if local else 'aligned'
                dst=HOME/'low'/f'{seed}_{v}_{mode}'
                if (dst/'done.json').exists():continue
                dst.mkdir(exist_ok=True,parents=True)
                roles=assignment(v,local)
                history={int(s):copy.deepcopy(rows) for s,rows in ref.items() if int(s)<=64}
                for n,rs in history.items():
                    for j,t,m in rs:
                        if roles[m[2]]=='X' and n in flip:m[-1]=1-m[-1]
                dump(dst/'observed.json',history)
                cool(78);torch.manual_seed(seed)
                net,opt,scale=setup_model()
                net.load_state_dict(source[0])
                opt.load_state_dict(copy.deepcopy(source[1]));scale.load_state_dict(copy.deepcopy(source[2]))
                for i,(sz,(x,y)) in enumerate(data,1):
                    if i in history:
                        u,z=batch([enc(t,m) for j,t,m in history[i]],sz)
                        x=torch.cat((x,u));y=torch.cat((y,z))
                    update(net,opt,scale,x,y,.000245)
                    if i in (64,192):test_model(net,dst,i-64)
                assert int(next(iter(opt.state.values()))['step'])==2470+192
                dump(dst/'done.json',dict(seed=seed,rotation=v,mode=mode,roles=roles,steps=192,
                    history_sha=sha(dst/'observed.json')))
                print('DONE',dst.name,time.asctime(),flush=True)
        del data,source
if __name__=='__main__':low()
