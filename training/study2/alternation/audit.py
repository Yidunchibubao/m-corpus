"""Audit the actual interventions and control counts independently of schedule generation."""
from design import HERE,SEEDS,DUAL,TARGET,FOCUS,HOLD,TRAIN,ARMS
from baseline import read,checked,group,means,form,sha,DATA
import collections,csv
OUT=HERE/'results'
def save(key,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def audit(partial=False):
    checks=[]
    for seed in SEEDS:
        tally=collections.defaultdict(list)
        totals=set()
        for v in range(4):
            p=HERE/'runs'/f'{seed}_{v}'
            if partial and not (p/'done.json').exists():continue
            cfg=read(p/'done.json')
            assert (cfg['seed'],cfg['rotation'],cfg['background_seed'],cfg['steps'])==(seed,v,seed+31500,384)
            assert sha(p/'observed.json')==cfg['history_sha']
            roles=cfg['roles'];log=read(p/'observed.json')
            assert set(roles)==set(FOCUS)
            assert sorted(roles[w] for w in DUAL)==sorted(ARMS)
            assert sorted(roles[w] for w in TARGET)==sorted(['P','E','B1','B2']*2)
            assert all(roles[w]=='H' for w in HOLD)
            assert list(map(int,log))==list(range(8,257,8))
            totals.add(tuple(cfg['tokens']))
            assert len(totals)==1
            worddata=collections.defaultdict(list)
            for step,rs in log.items():
                shared=int(step)%16==0
                assert len({r['frame'] for r in rs})==1
                assert len(set(r['word'] for r in rs))==len(rs)
                counts=collections.Counter(r['kind'] for r in rs)
                assert counts==({'base':16} if shared else {'more':4,'er':2,'base':2})
                for r in rs:
                    w=r['word'];k=r['kind'];f=r['frame']
                    a,verb=TRAIN[f]
                    assert r['text']==f'the {a} {verb} '+form(w,k)+'.'
                    assert r['m']==[a,verb,w,int(k!='base')]
                    if w in TARGET:assert k!='er'
                    worddata[w].append((shared,k,f))
            for w,arm in roles.items():
                rows=worddata[w]
                assert sorted(f for shared,k,f in rows if shared)==list(range(16))
                specs=[(k,f) for shared,k,f in rows if not shared]
                if arm in ('H','B1','B2'):assert not specs
                else:assert sorted(f for k,f in specs)==list(range(16))
                obs=collections.Counter(k for k,f in specs)
                want={'M16':{'more':16},'R16':{'er':16},'MixA':{'more':8,'er':8},'MixB':{'more':8,'er':8},'P':{'more':16},'E':{'base':16}}.get(arm,{})
                assert obs==want
                if arm in ['MixA','MixB']:
                    assert specs[-1][0]==('er' if arm=='MixA' else 'more')
                    for j in (0,1):
                        assert sorted(collections.Counter(TRAIN[f][j] for k,f in specs if k=='er').values())==[2]*4
                    assert all(sum(k=='er' for k,f in specs[t:t+4])==2 for t in range(0,16,4))
                tally[w].append((arm,specs))
            for d in [0,128]:
                assert (p/f'delay{d}.pt').is_file()
                rs=checked(p/f'test{d}.csv')
                assert len(rs)==988
            checks.append(dict(seed=seed,v=v,sentences=sum(map(len,log.values())),er=sum(r['kind']=='er' for rs in log.values() for r in rs),
                more=sum(r['kind']=='more' for rs in log.values() for r in rs),tokens=sum(cfg['tokens']),hash=cfg['history_sha']))
        if len(tally[DUAL[0]])==4:
            for w in DUAL:
                spec=dict(tally[w])
                assert set(spec)==set(ARMS)
                assert len({tuple(f for k,f in items) for items in spec.values()})==1
                assert all(a[0]!=b[0] for a,b in zip(spec['MixA'],spec['MixB']))
            for w in TARGET:assert set(dict(tally[w]))=={'P','E','B1','B2'}
    print('audit passed for',len(checks),'branches')
    if not partial:
        assert len(checks)==12
        save('audit',checks)
if __name__=='__main__':
    import sys
    audit('--partial' in sys.argv)
