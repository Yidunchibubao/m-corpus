"""Check every branch, including the exact observed trials in the treatment contrast."""
from bridge import *
from assess import table
import statistics as st
def summarize():
    cells=[]
    audits=[]
    for c,s,a in itertools.product(CONDITIONS,SEEDS,arms):
        folder=dest/c/str(s)/a
        cfg=read(folder/'done.json')
        assert cfg['origin']==sha(HERE/c/'base'/str(s)/'origin.pt')
        assert cfg['plan']==sha(HERE/'BRIDGE.md') and cfg['history']==sha(folder/'observed.json')
        assert (cfg['c'],cfg['seed'],cfg['arm'],cfg['steps'])==(c,s,a,256)
        log=read(folder/'observed.json')
        assert list(map(int,log))==([] if a=='replay' else list(range(8,129,8)))
        if a!='replay':
            for w in m.F:
                expected=[item(w,*f,a) for f in TRAIN]
                assert sorted(t for sub in log.values() for t,q in sub if q[3]==w)==sorted(t for t,q in expected)
            for step,sub in log.items():
                assert [q[3] for t,q in sub]==m.F
                for t,q in sub:assert [t,q]==item(q[3],*q[:3],a)
                if a=='joint':
                    solo=read(folder.parent/'solo'/'observed.json')[step]
                    assert all(q[1:4]==v[1:4] for (t,q),(u,v) in zip(sub,solo,strict=True))
                    assert tuple(sub[0][1][:3]) in TRAIN
        audits.append(dict(condition=c,seed=s,arm=a,exposures=sum(map(len,log.values())),steps=cfg['steps'],origin=cfg['origin']))
        assess.DATA=dest/c
        for d in [0,128]:
            assert (folder/f'delay{d}.pt').exists()
            rs=checked(folder,d)
            recall=table(folder/f'recall{d}.csv')
            recalls={}
            for f,sub in group(recall,['word','frame']):
                recalls[f['word'],f['frame']]=st.mean(float(r['top']) for r in sub)
            for label,sub in group(rs,['group','word']):
                t=metrics(sub)
                for frame in ('joint','make','single','direct'):
                    t[frame+'_recall']=recalls[label['word'],frame]
                cells.append(dict(condition=c,seed=s,arm=a,delay=d,**label,**t))
    assert len(audits)==18 and len(cells)==18*2*len(m.V)
    save(dest/'audit.csv',audits)
    save(dest/'cells.csv',cells)
    keys=list(cells[0])[6:]
    assert keys[0]=='direct'
    seeds=agg(cells,['condition','delay','arm','group','seed'],keys)
    save(dest/'seeds.csv',seeds)
    means=agg(cells,['condition','delay','arm','group'],keys)
    save(dest/'means.csv',means)
    effects=[]
    for f,sub in group(seeds,['condition','delay','group','seed']):
        by={r['arm']:r for r in sub}
        for ref in ['replay','solo']:
            effects.append(dict(**f,ref=ref,**{k:by['joint'][k]-by[ref][k] for k in keys}))
    save(dest/'paired.csv',effects)
    gates=[]
    for f,sub in group(means,['condition','delay','arm']):
        by={r['group']:r for r in sub}
        n=len({r['word'] for r in cells if all(r[k]==v for k,v in f.items()) and r['group']=='target' and r['direct']>0})
        diag=dict(dev=by['dev']['direct'],held=by['held']['direct'],target=by['target']['direct'],
            target_items=n,solo=by['target']['solo'],trained_direct=by['direct']['direct'],trained_make=by['make']['make'])
        gates.append(dict(**f,**diag,meets_reference=all(x>=y for x,y in zip(diag.values(),(.4,.4,.15,4,.75,.75,.75),strict=True))))
    save(dest/'reference.csv',gates)
    for g in gates:print(*g.values())
if __name__=='__main__':summarize()
