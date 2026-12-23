"""Use identical training schedules to choice, varying word-specific order diversity."""
from pathlib import Path
import sys
DEST=Path(__file__).resolve().parent
sys.path.insert(0,str(DEST.parent/'choice'))
import train as parent
from train import *
import checks
SOURCE=HOME
original_events=parent.events
def design(seed):
    # Pair neighboring occurrences for each adverb, and counterbalance within every panel.
    h=read(SOURCE/'A'/'base'/str(seed)/'observed.json')
    pool=defaultdict(list)
    for step,rows in h.items():
        q=rows[0][1]
        if q[4]=='joint' and len(q)==6:pool[q[-1]].append(int(step))
    assert set(pool)==set(TIMES) and all(len(a)==8 for a in pool.values())
    rng=random.Random(701029+seed)
    early=defaultdict(set)
    for x in TIMES:
        for a,b in zip(pool[x][::2],pool[x][1::2],strict=True):
            for ws in GROUPS.values():
                first=set(rng.sample(ws,len(ws)//2))
                early[a].update(first)
                early[b].update(set(ws)-first)
    return early
def make(s,r,history):
    pat=design(s)
    for j,rows in history.items():
        if int(j) in pat:
            for row in rows:
                q=row[1]
                is_early=(q[3] in pat[int(j)])==(r=='A')
                row[0]=joint(q,'early' if is_early else 'late')
    return history
def events(seq,s,r):
    old=original_events(seq,s,r)
    assert {str(j):rows for j,rows in old.items()}==read(SOURCE/r/'base'/str(s)/'observed.json')
    new=make(s,r,old)
    assert {str(j):rows for j,rows in new.items()}==read(DEST/'schedule'/f'{s}_{r}.json')
    return new
def check(seed,r,h):
    old=read(SOURCE/r/'base'/str(seed)/'observed.json')
    assert list(h)==list(old)
    pos=defaultdict(Counter);changed=Counter()
    for j,batch in h.items():
        current={}
        for (x,q),(y,v) in zip(batch,old[j],strict=True):
            assert q==v and Counter(net.tokens(x))==Counter(net.tokens(y))
            assert len(net.encode(x,q)[0])==len(net.encode(y,v)[0])<=48
            if q[4]=='joint' and len(q)==6:
                k=checks.timed_order(x,q)
                pos[q[3]][k,q[-1]]+=1
                current[q[3]]=k
                changed[q[3]]+=int(x!=y)
            else:assert x==y
        if current:
            for ws in GROUPS.values():
                assert Counter(current[w] for w in ws)==dict(early=len(ws)//2,late=len(ws)//2)
    out=[]
    for w in FOCUS:
        assert all(pos[w][o,x]==4 for o in ('early','late') for x in TIMES)
        assert changed[w]==16
        out.append(dict(seed=seed,rep=r,word=w,single=32,bare_joint=32,early=16,late=16,causal=0,changed=changed[w]))
    return out
def paircheck(s,h):
    assert len(h)==2
    for j,rs in h[0].items():
        for (x,q),(y,t) in zip(rs,h[1][j],strict=True):
            assert q==t and (x!=y)==(q[4]=='joint' and len(q)==6)
def validate(completed):
    out=[]
    for s in RUNS:
        checks.audit_pair(s)
        logs=[]
        for r in REPS:
            p=DEST/r/'base'/str(s)
            original=SOURCE/r/'base'/str(s)
            path=DEST/'schedule'/f'{s}_{r}.json'
            if completed:
                cfg=read(p/'done.json')
                assert cfg['history']==sha(path)==sha(p/'observed.json')
                assert cfg['seed']==s and cfg['rep']==r and cfg['background']==sha(DATASET/'background.jsonl')
                assert cfg['steps']==read(original/'done.json')['steps']
                assert cfg['model']==sha(p/'delayed.pt') and cfg['immediate']==sha(p/'immediate.pt')
                assert (p/'optimizer.pt').is_file()
                assert set(read(p/'labels.json').values())=={'mixed'}
                h=read(p/'observed.json')
            else:
                h=make(s,r,read(original/'observed.json'))
                dump(path,h)
            out+=check(s,r,h)
            logs.append(h)
        paircheck(s,logs)
    save(DEST/('observed_check.csv' if completed else 'planned_check.csv'),out)
    print('Verified',len(out),'histories. Completed:',completed,flush=True)
def prepare():
    assert not any((DEST/r/'base').exists() for r in REPS)
    (DEST/'schedule').mkdir(exist_ok=True)
    (DEST/'test').mkdir(exist_ok=True)
    (DEST/'test'/'tests.json').write_bytes((SOURCE/'test'/'tests.json').read_bytes())
    assert sha(DATASET/'background.jsonl')==read(DATASET/'manifest.json')['sha']
    validate(False)
    dump(DEST/'manifest.json',dict(seeds=RUNS,plan=sha(DEST/'PLAN.md'),source=sha(SOURCE/'train.py'),
        bg=sha(DATASET/'background.jsonl'),dev=sha(DATASET/'tests.json'),test=sha(DEST/'test'/'tests.json')))
def verify_config():
    info=read(DEST/'manifest.json')
    assert info['plan']==sha(DEST/'PLAN.md') and info['source']==sha(SOURCE/'train.py')
    assert info['seeds']==RUNS and info['bg']==sha(DATASET/'background.jsonl')
    assert info['dev']==sha(DATASET/'tests.json')
    assert info['test']==sha(DEST/'test'/'tests.json')==sha(SOURCE/'test'/'tests.json')
def run():
    verify_config()
    parent.HOME=DEST
    parent.events=events
    # parent.events resolves label dynamically. Preserve original assignments while
    # recreating the reference schedule. Record mixed labels after fitting instead.
    setup=net.setup
    state={}
    def capture(s):
        obj,opt,sc=setup(s)
        state['opt']=opt;state['scale']=sc
        return obj,opt,sc
    net.setup=capture
    bg=net.background()
    for s,r in itertools.product(RUNS,REPS):
        p=DEST/r/'base'/str(s)
        if (p/'optimizer.pt').exists():
            assert (p/'done.json').exists()
            continue
        assert not (p/'done.json').exists()
        parent.fit(bg,s,r)
        dump(p/'labels.json',{w:'mixed' for w in FOCUS})
        torch.save((state['opt'].state_dict(),state['scale'].state_dict()),p/'optimizer.pt')
        state.clear()
    net.setup=setup
    validate(True)
if __name__=='__main__':
    for arg in sys.argv[1:]:{'prepare':prepare,'train':run,'check':lambda:validate(True)}[arg]()
