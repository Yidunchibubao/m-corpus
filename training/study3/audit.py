"""Independent schedule and label checks on observed events."""
from assess import *
def folder(s,v,mode):return ROOT/'runs'/f'{s}_{v}_{mode}'
def audit(partial=False):
    logs=[]
    assert sha(CACHE)==read(DATA/'manifest.json')['clean_sha']
    assert sha(DATA/'background.jsonl')==read(DATA/'manifest.json')['sha']
    for s in SEEDS:
        counts=set();roles=collections.defaultdict(list)
        for v in range(4):
            p,q=[folder(s,v,k) for k in ('aligned','local')]
            if partial and not (q/'done.json').exists():continue
            both=[]
            for path,md in [(p,'aligned'),(q,'local')]:
                cfg=read(path/'done.json');obs=read(path/'observed.json')
                assert (cfg['seed'],cfg['v'],cfg['steps'],cfg['mode'],cfg['bg_seed'])==(s,v,384,md,s+35000)
                assert cfg['history']==sha(path/'observed.json')
                counts.add(tuple(cfg['counts']))
                assert len(counts)==1 and len(cfg['counts'])==32
                data=collections.defaultdict(list)
                assert list(map(int,obs))==list(range(8,257,8))
                for n,rs in obs.items():
                    shared=int(n)%16==0
                    assert len(rs)==(12 if shared else 6) and len({r['word'] for r in rs})==len(rs)
                    assert len({r['frame'] for r in rs})==1
                    for r in rs:
                        w=r['word'];a=cfg['roles'][w];f=r['frame']
                        if not shared:assert a in ('P','E','J','X')
                        kind='joint' if shared or a=='J' else ('make' if a in ['X','P'] else 'solo')
                        t,m=item(w,*TRAIN[f],kind)
                        assert r['text']==t and r['m'][:4]==m[:4]
                        if a!='X':assert r['m']==m
                        data[w].append((n,f,shared,r))
                assert set(data)==set(F)
                for w,rs in data.items():
                    arm=cfg['roles'][w]
                    if md=='aligned':roles[w].append(arm)
                    assert (arm=='H')==(w in H)
                    for shared in (True,False):
                        assert sorted(f for _,f,sh,r in rs if sh==shared)==(list(range(16)) if shared or arm not in ('B','H') else [])
                assert collections.Counter(r['m'][-1] for rs in obs.values() for r in rs)==dict(single=32,cause=32,joint=224)
                assert all((path/f'delay{d}.pt').exists() for d in [0,128])
                both.append(data)
            diffs=collections.defaultdict(list)
            for w in F:
                for a,b in zip(both[0][w],both[1][w],strict=True):
                    assert a[:3]==b[:3]
                    if a!=b:
                        x,y=a[3],b[3]
                        assert x['text']==y['text'] and x['m'][:4]==y['m'][:4]
                        assert {x['m'][-1],y['m'][-1]}=={'joint','cause'}
                        diffs[w].append(a[1])
            assert set(diffs)=={w for w in T if cfg['roles'][w]=='X'} and len(diffs)==2
            for w,frames in diffs.items():
                assert sorted(collections.Counter(frames).values())==[2]*8
                for j in range(3):assert sorted(collections.Counter(TRAIN[k][j] for k in frames).values())==[4]*4
            logs.append(dict(seed=s,v=v,critical=288,flips=sum(map(len,diffs.values())),tokens=sum(cfg['counts']),
                focus=' '.join(diffs),baseline_pass=cfg['baseline_pass']))
        if not partial:assert all(sorted(roles[w])==['B','E','J','P'] for w in T)
    print('Verified pairs:',len(logs))
    if not partial:
        assert len(logs)==12
        write('audit',logs)
if __name__=='__main__':audit('--partial' in sys.argv)
