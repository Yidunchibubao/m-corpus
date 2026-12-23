"""Read both training streams and verify matching independently of generator."""
from experiment import *
def check():
    left,right=[HERE/c/'dev' for c in CONDITIONS]
    for f in ('tests.json','vocab.json'):
        assert sha(left/f)==sha(right/f)
    assert sha(left.parent/'test'/'tests.json')==sha(right.parent/'test'/'tests.json')
    for p in (left,right):
        info=read(p/'manifest.json')
        assert info['parent']==sha(DATA/'background.jsonl') and info['plan']==sha(HERE/'PLAN.md')
        assert info['sha']==sha(p/'background.jsonl')
    counts=collections.Counter()
    contexts=collections.defaultdict(collections.Counter)
    diff=natural=controlled=0
    with (left/'background.jsonl').open(encoding='utf8') as a,(right/'background.jsonl').open(encoding='utf8') as b:
        for x,y in zip(a,b,strict=True):
            i,t,q=json.loads(x)
            j,u,v=json.loads(y)
            assert q==v and not m.LEAK.search(t) and not m.LEAK.search(u)
            if not q:
                assert x==y
                natural+=1
                continue
            controlled+=1
            a1,b1,modal,w,r=q
            assert w in D+M and w not in m.F
            if x!=y:
                assert w in ALT and r=='cause'
                assert (len(net.encode(t,q)[0])-1)//16==(len(net.encode(u,q)[0])-1)//16
                diff+=1
            for label,s in zip(CONDITIONS,(t,u)):
                k='solo' if r=='single' else 'joint' if r=='joint' else 'make' if ' make ' in s else 'direct'
                assert [s,q]==item(w,a1,b1,modal,k)
                counts[label,w,k]+=1
                if w in ALT and r=='cause':contexts[label,a1,b1,modal][k]+=1
    assert len(contexts)==1024 and all(v==dict(direct=7,make=1) for v in contexts.values())
    assert diff==896
    rows=[]
    for label,w in itertools.product(CONDITIONS,D+M):
        x=[counts[label,w,k] for k in ['solo','joint','direct','make']]
        n=64 if label=='mixed' and w in ALT else 512 if w in M+['relax'] else 0
        assert x==[96,512,512-n,n]
        rows.append(dict(condition=label,word=w,solo=x[0],joint=x[1],direct=x[2],make=x[3]))
    save(HERE/'exposure.csv',rows)
    info=dict(natural=natural,controlled=controlled,changed_lines=diff,paired_contexts=len(contexts)//2,matched_M=True,matched_buckets=True)
    dump(HERE/'checks.json',info)
    print(info)
if __name__=='__main__':check()
