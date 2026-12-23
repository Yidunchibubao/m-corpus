"""Independent checks on the serialized background, histories and paired assignments."""
from train import *
def timed_order(t,q):
    a,b,u,w,k,x=q
    assert k=='joint' and x in TIMES
    tokens=t.removesuffix('.').split()
    assert t.endswith('.')
    if tokens==[a,u,w,x,'along','with',b]:return 'early'
    assert tokens==[a,'along','with',b,u,w,x]
    return 'late'
def audit_bg():
    src=SHARED/'background.jsonl';dst=DATASET/'background.jsonl'
    info=read(DATASET/'manifest.json')
    assert info['source']==sha(src) and info['sha']==sha(dst) and info['plan']==sha(HOME/'PLAN.md')
    group_counts=defaultdict(Counter);counts=Counter()
    assert not set(JOINT)&{r[1:] for r in TEST}
    assert len(set(net.SEM.values()))==len(net.SEM)
    with src.open(encoding='utf8') as f,dst.open(encoding='utf8') as g:
        for x in f:
            i,t,q=json.loads(x)
            if not q and m.LEAK.search(t):
                counts['filtered']+=1
                continue
            j,v,z=json.loads(next(g))
            assert i==j and not m.LEAK.search(v)
            if not q:
                assert x==json.dumps([j,v,z])+'\n'
                counts['natural']+=1
                continue
            q[3]=SHIFT.get(q[3],q[3])
            assert q==z and q[3] not in FOCUS
            if len(q)==6 and q[4]=='joint':
                order=timed_order(v,q)
                group_counts[q[3],q[5]][order]+=1
                counts[order]+=1
            else:
                expected=' '.join(SHIFT.get(tok.rstrip('.'),tok.rstrip('.'))+('.' if tok.endswith('.') else '') for tok in t.split())
                assert expected==v
            if q[4]=='cause':counts['make' if ' make ' in v else 'direct']+=1
            counts['controlled']+=1
        assert next(g,None) is None
    assert len(group_counts)==33*4 and all(x==dict(early=32,late=32) for x in group_counts.values())
    assert counts['controlled']==32480 and counts['direct']==11648 and counts['make']==768
    assert all(counts[k]==info[k] for k in ['early','late','natural','filtered'])
    assert {r['word'] for r in read(DATASET/'tests.json')}==set(NEW+PURE+M)
    assert {r['word'] for r in read(HOME/'test'/'tests.json')}==set(T+H)
    dump(HOME/'background_check.json',dict(**counts,balanced_subgroups=len(group_counts)))
    print('Background checked',counts)
def audit_pair(s):
    histories=[];labs=[];steps=set();rows=[]
    for rep in REPS:
        p=HOME/rep/'base'/str(s)
        cfg=read(p/'done.json')
        assert cfg['seed']==s and cfg['rep']==rep and cfg['background']==sha(DATASET/'background.jsonl')
        assert cfg['model']==sha(p/'delayed.pt') and cfg['immediate']==sha(p/'immediate.pt')
        assert cfg['history']==sha(p/'observed.json')
        history=read(p/'observed.json');lab=read(p/'labels.json')
        histories.append(history);labs.append(lab);steps.add(cfg['steps'])
        assert len(history)==96 and max(map(int,history))+129==cfg['steps']
        for panel,words in GROUPS.items():
            assert Counter(lab[w] for w in words)==dict(early=len(words)//2,late=len(words)//2)
        for w in FOCUS:
            forms=Counter();timing=Counter();tuples=Counter()
            for batch in history.values():
                assert [q[3] for t,q in batch]==FOCUS
                for text,q in batch:
                    if q[3]!=w:continue
                    a,b,u,v,rel=q[:5]
                    assert rel in ['joint','single']
                    if rel=='joint':tuples[(a,b,u)]+=1
                    else:tuples[(None,b,u)]+=1
                    if rel=='joint' and len(q)==6:
                        assert timed_order(text,q)==lab[w]
                    else:
                        base,_=item(w,a,b,u,'solo' if rel=='single' else 'joint')
                        assert text==(base if len(q)==5 else base[:-1]+' '+q[5]+'.')
                    if len(q)==6:timing[(rel,q[5])]+=1
                    forms[rel]+=1
            assert all(timing['single',x]==4 and timing['joint',x]==8 for x in TIMES)
            assert forms==dict(single=32,joint=64)
            assert tuples==Counter(JOINT+[(None,b,u) for a,b,u in TRAIN]*2)
            rows.append(dict(seed=s,rep=rep,word=w,position=lab[w],steps=cfg['steps'],single=32,joint=64,
                             timed_joint=32,causal=0,verb_before_period=48,verb_before_adverb=48))
    assert len(steps)==1 and list(histories[0])==list(histories[1])
    assert all(labs[0][w]!=labs[1][w] for w in FOCUS)
    n=0
    for j,left in histories[0].items():
        right=histories[1][j]
        for (t,q),(v,z) in zip(left,right,strict=True):
            assert q==z and Counter(net.tokens(t))==Counter(net.tokens(v))
            assert len(net.encode(t,q)[0])==len(net.encode(v,z)[0])<=48
            assert (t!=v)==(q[4]=='joint' and len(q)==6)
            n+=t!=v
    assert n==512
    return rows
def audit_runs():
    rows=[row for s in RUNS for row in audit_pair(s)]
    save(HOME/'exposures.csv',rows)
    print('Checked',len(rows),'word histories')
if __name__=='__main__':
    audit_bg()
    if '--full' in sys.argv:audit_runs()
