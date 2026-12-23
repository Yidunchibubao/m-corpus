"""Positive-only exploratory transfer check with background replay."""
from experiment import *
import copy
import math
from binding import route_test
from assess import metrics,group,agg,checked
dest=HERE/'bridge'
arms=['replay','solo','joint']
def fit(c,s,arm,src,batches):
    out=dest/c/str(s)/arm
    if (out/'done.json').exists():return
    out.mkdir(parents=True,exist_ok=True)
    net.cool(78)
    obj,opt,sc=net.setup(s)
    obj.load_state_dict(src[0])
    opt.load_state_dict(copy.deepcopy(src[1]))
    sc.load_state_dict(copy.deepcopy(src[2]))
    first=int(next(iter(opt.state.values()))['step'])
    order=random.Random(s+13000).sample(range(16),16)
    events={} if arm=='replay' else {8*(j+1):[item(w,*TRAIN[k],arm) for w in m.F] for j,k in enumerate(order)}
    dump(out/'observed.json',events)
    losses=[]
    for i,(n,(x,y)) in enumerate(batches,1):
        if i in events:
            u,z=net.batch([net.encode(t,q) for t,q in events[i]],n)
            x=torch.cat((x,u));y=torch.cat((y,z))
        losses.append(net.update(obj,opt,sc,x,y))
        if i in (128,256):
            net.DATA=dest/c
            net.evaluate(obj,out,i-128)
            obj.eval()
            save(out/f'recall{i-128}.csv',route_test(obj,c,s))
            obj.train()
            torch.save(obj.state_dict(),out/f'delay{i-128}.pt')
    loss=float(torch.stack(losses).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==first+256
    dump(out/'done.json',dict(c=c,seed=s,arm=arm,steps=256,history=sha(out/'observed.json'),
        origin=sha(HERE/c/'base'/str(s)/'origin.pt'),plan=sha(HERE/'BRIDGE.md'),loss=loss))
    print('COMPLETED',c,s,arm,flush=True)
def main():
    for c in CONDITIONS:
        root=config(c)
        (dest/c).mkdir(parents=True,exist_ok=True)
        dump(dest/c/'tests.json',read(root/'dev'/'tests.json')+read(root/'test'/'tests.json'))
        bg=net.background()
        for s in SEEDS:
            src=torch.load(root/'base'/str(s)/'origin.pt',map_location='cpu',weights_only=True)
            batches=[]
            for i,(n,rs) in enumerate(net.schedule(bg,s+35000)[:256],1):
                if i%8==0 and i<=128:n=max(n,32)
                batches.append((n,net.batch(rs,n)))
            for arm in arms:fit(c,s,arm,src,batches)
            del batches,src
        del bg
if __name__=='__main__':main()
