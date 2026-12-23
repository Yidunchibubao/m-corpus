"""Check paired order and input, using the serialized records and saved event logs."""
from trial import *
from contextlib import ExitStack
def check_corpora():
    roots=[HERE/c/'dev' for c in RATES]
    for p in roots:
        v=read(p/'manifest.json')
        assert v['sha']==sha(p/'background.jsonl') and v['parent']==sha(DATA/'background.jsonl') and v['plan']==sha(HERE/'PLAN.md')
        assert sha(p/'tests.json')==sha(roots[0]/'tests.json') and sha(p/'vocab.json')==sha(roots[0]/'vocab.json')
        assert sha(p.parent/'test'/'tests.json')==sha(roots[0].parent/'test'/'tests.json')
    assert not set(JOINT)&{tuple(x[1:]) for x in TEST}
    n=collections.Counter();counts=collections.Counter()
    with ExitStack() as es:
        files=[es.enter_context((p/'background.jsonl').open(encoding='utf8')) for p in roots]
        for lines in zip(*files,strict=True):
            trio=list(map(json.loads,lines))
            q=trio[0][2]
            if q is None:
                assert len(set(lines))==1 and not m.LEAK.search(trio[0][1])
                n['natural']+=1
                continue
            n['controlled']+=1
            a,b,u,w,rel=q
            assert w not in m.F
            bins=set();flags=[]
            for c,(i,t,mr) in zip(RATES,trio,strict=True):
                assert q==mr and not m.LEAK.search(t)
                k='solo' if rel=='single' else 'joint' if rel=='joint' else 'make' if ' make ' in t else 'direct'
                assert item(w,a,b,u,k)==[t,q]
                bins.add(math.ceil(len(net.encode(t,q)[0])/16))
                counts[c,w,k]+=1
                flags.append(k=='make')
            assert len(bins)==1 and flags==sorted(flags,reverse=True)
            if len(set(lines))>1:
                assert w in ALTS and rel=='cause'
                n['changed']+=1
    assert n['changed']==16*(240-8)
    rows=[]
    for c,limit in RATES.items():
        for w in ALTS+PURE+M:
            nk=limit if w in ALTS else 64 if w in M else 0
            nd=0 if w in M else 512-nk
            exp=dict(solo=96,joint=512,make=nk,direct=nd)
            assert all(counts[c,w,k]==v for k,v in exp.items())
            rows.append(dict(condition=c,word=w,**exp))
    save(HERE/'background_items.csv',rows)
    dump(HERE/'audit.json',dict(**n,plan=sha(HERE/'PLAN.md'),same_M=True,same_bins=True,nested=True))
    print('Corpus audit',n,flush=True)
def check_histories():
    audits=[]
    for s in SEEDS:
        pairs=set()
        for c in RATES:
            p=HERE/c/'base'/str(s)
            log=read(p/'observed.json')
            v=read(p/'done.json')
            assert v['seed']==s and v['history']==sha(p/'observed.json') and v['origin']==sha(p/'origin.pt')
            assert v['background']==sha(HERE/c/'dev'/'background.jsonl')
            pairs.add((v['steps'],v['history']))
            assert len(log)==96 and v['steps']-1-max(map(int,log))==128
            assert all([q[3] for t,q in rows]==m.F for rows in log.values())
            for w in m.F:
                observed=[pair for rows in log.values() for pair in rows if pair[1][3]==w]
                expected=[item(w,*row,'solo') for row in TRAIN]*2+[item(w,*row,'joint') for row in JOINT]
                assert sorted(observed)==sorted(expected)
            audits.append(dict(condition=c,seed=s,steps=v['steps'],history=v['history'],origin=v['origin'],solo=32,joint=64,delay=128))
        assert len(pairs)==1
    save(HERE/'histories.csv',audits)
if __name__=='__main__':check_corpora()
