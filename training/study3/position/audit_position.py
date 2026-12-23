"""Independent assertions on saved stimuli, pairings and exposures."""
from train_position import *
from collections import Counter,defaultdict
def plain(t,q):
    if len(q)==5:return t,'bare'
    assert len(q)==6 and q[5] in TIMES
    x=q[5]
    if t.startswith(x+' '):return t[len(x)+1:],'front'
    assert t.endswith(' '+x+'.')
    return t[:-len(x)-2]+'.','post'
def audit_bg():
    src=ORIG/'dev'/'background.jsonl'
    bg=SHARED/'background.jsonl'
    info=read(SHARED/'manifest.json')
    assert info['sha']==sha(bg) and info['source']==sha(src) and info['plan']==sha(SHARED.parent/'PLAN.md')
    assert read(SHARED/'vocab.json')['surface']==read(ORIG/'dev'/'vocab.json')['surface']
    by=defaultdict(Counter)
    totals=Counter()
    with src.open(encoding='utf8') as lf,bg.open(encoding='utf8') as rf:
        for x,y in zip(lf,rf,strict=True):
            j,s,z=json.loads(x)
            i,t,q=json.loads(y)
            assert not m.LEAK.search(t)
            if z is None:
                assert x==y
                totals['natural']+=1
                continue
            base,pos=plain(t,q)
            assert (j,s,z)==(i,base,q[:5])
            assert len(net.encode(t,q)[0])<=32
            form=z[-1] if z[-1]!='cause' else 'make' if ' make ' in s else 'direct'
            by[z[3],form][pos]+=1
            totals[pos]+=1;totals[form]+=1
    for sub in by.values():assert sub['bare']==2*sub['front']==2*sub['post']
    assert totals['direct']==11648 and totals['make']==768
    assert totals['front']==totals['post']==8120 and totals['natural']==108323
    dump(LOC/'background_check.json',dict(**totals,forms_checked=len(by)))
    print(totals)
def validate_pair(s,logs,labels):
    assert list(logs[0])==list(logs[1]) and len(logs[0])==96
    for words in PANELS.values():
        for lab in labels:assert Counter(lab[w] for w in words)==dict(front=len(words)//2,post=len(words)//2)
    for w in m.F:assert {lab[w] for lab in labels}=={'front','post'}
    results=[]
    for key in logs[0]:
        post=[]
        for pair in zip(*(log[key] for log in logs),strict=True):
            (x,q),(y,r)=pair
            assert q==r and Counter(net.tokens(x))==Counter(net.tokens(y))
            assert len(net.encode(x,q)[0])==len(net.encode(y,q)[0])<=32
            assert (x!=y)==(len(q)==6)
            if x!=y:post.append(plain(x,q)[1])
        if post:assert Counter(post)==dict(front=8,post=8)
    for rep,log,lab in zip(REPS,logs,labels,strict=True):
        assert all([q[3] for t,q in rs]==m.F for rs in log.values())
        for w in m.F:
            pairs=[(t,q) for rs in log.values() for t,q in rs if q[3]==w]
            raw=[];adv=Counter();types=Counter()
            for t,q in pairs:
                text,pos=plain(t,q)
                raw.append([text,q[:5]])
                assert pos in ['bare',lab[w]]
                if pos!='bare':adv[q[4],q[-1]]+=1
                types[pos]+=1
            assert sorted(raw)==sorted([item(w,*k,'solo') for k in TRAIN]*2+[item(w,*k,'joint') for k in JOINT])
            assert all(adv['single',x]==4 and adv['joint',x]==8 for x in TIMES)
            assert types['bare']==types[lab[w]]==48
            results.append(dict(seed=s,rep=rep,word=w,position=lab[w],bare=48,temporal=48,single=32,joint=64,causative=0))
    return results
def audit_runs():
    rows=[]
    for s in SEEDS:
        logs=[];labs=[];steps=set()
        for rep in REPS:
            p=LOC/rep/'base'/str(s)
            cfg=read(p/'done.json')
            assert cfg['history']==sha(p/'observed.json') and cfg['origin']==sha(p/'origin.pt')
            assert cfg['background']==sha(SHARED/'background.jsonl')
            steps.add(cfg['steps'])
            logs.append(read(p/'observed.json'));labs.append(read(p/'labels.json'))
            assert max(map(int,logs[-1]))+129==cfg['steps']
        assert len(steps)==1
        rows+=validate_pair(s,logs,labs)
    save(LOC/'exposures.csv',rows)
    print('Checked exposure histories:',len(rows))
if __name__=='__main__':
    audit_bg()
    if '--background' not in sys.argv:audit_runs()
