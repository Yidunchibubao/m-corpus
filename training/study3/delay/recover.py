from pathlib import Path
import sys, random, numpy as np, contextlib, io, time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'variety'))
import mixed as m
import torch
net=m.net
def load(path):return torch.load(path,map_location='cpu',weights_only=True)
def location(s,r):return D/'states'/str(s)/r
def previous(s,r):return m.DEST/r/'base'/str(s)
def compare(a,b):
    assert a.keys()==b.keys()
    return max((a[k].cpu()-b[k].cpu()).abs().max().item() for k in a)
def recover():
    m.verify_config()
    bg=net.background()
    base_setup,base_eval=net.setup,net.evaluate
    state={}
    def setup(seed):
        obj,opt,sc=base_setup(seed)
        state.update(opt=opt,sc=sc)
        return obj,opt,sc
    def capture(obj,p,d):
        with contextlib.redirect_stdout(io.StringIO()):base_eval(obj,p,d)
        if not d:
            opt=state['opt']
            step=int(next(iter(opt.state.values()))['step'])
            assert step==2092
            torch.save(dict(model=obj.state_dict(),optimizer=opt.state_dict(),amp=state['sc'].state_dict(),
                step=step,random=random.getstate(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),plan=m.sha(D/'PLAN.md')),p/'state.pt')
            a=np.random.get_state()
            m.dump(p/'numpy.json',[a[0],a[1].tolist(),*a[2:]])
    net.setup=setup;net.evaluate=capture
    m.parent.events=m.events
    for s,r in m.itertools.product(m.RUNS,m.REPS):
        old=previous(s,r); q=location(s,r)
        m.parent.HOME=q
        p=q/r/'base'/str(s)
        m.parent.fit(bg,s,r)
        cfg=m.read(old/'done.json')
        assert cfg['history']==m.sha(p/'observed.json') and cfg['background']==m.sha(m.DATASET/'background.jsonl')
        stat=dict(seed=s,rep=r,plan=m.sha(D/'PLAN.md'),state=m.sha(p/'state.pt'))
        for d,f,k in [(0,'immediate.pt','immediate'),(128,'delayed.pt','model')]:
            assert m.sha(old/f)==cfg[k]
            stat['diff'+str(d)]=compare(load(old/f),load(p/f))
            a,b=[m.table(t/f'test{d}.csv') for t in [p,old]]
            stat['raw'+str(d)]=sum(x['raw']!=y['raw'] for x,y in zip(a,b,strict=True))
            stat['changed'+str(d)]=sum(x['decision']!=y['decision'] for x,y in zip(a,b,strict=True))
        assert compare(load(p/'state.pt')['model'],load(p/'immediate.pt'))==0
        m.dump(q/'validation.json',stat)
        print(stat,flush=True)
        state.clear()
if __name__=='__main__':recover()
