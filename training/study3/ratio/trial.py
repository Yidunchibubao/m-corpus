from pathlib import Path
import sys,time,math
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import materials as m
from materials import *
DEV='march rush wake spin'.split()
ALTS='roll rock swing bounce change improve heal burn dry cool warm slow relax freeze hide stretch'.split()
PURE=[w for w in D if w not in DEV+ALTS]
assert len(PURE)==7 and set(ALTS)<=set(D)
m.F=F+DEV
m.V=V+DEV[:2]
m.WORDS=WORDS+DEV[:2]
m.LEAK=re.compile(LEAK.pattern+'|march|rush|wak|wok|spin|spun')
RATES={'D64':240,'D82':96,'D94':8}
JOINT=list(itertools.product(NAMES[:4],NAMES[4:8],MOD))
import model as net
import torch,assess
def config(c,folder='dev'):
    net.ROOT=HERE/c
    net.DATA=assess.DATA=net.ROOT/folder
    return net.ROOT
def prepare():
    assert sha(DATA/'background.jsonl')==read(DATA/'manifest.json')['sha']
    ids={k:v[0] for k,v in read(DATA/'anchors.json').items()}
    dev=[]
    for w in DEV:
        for tag,a,b,u in TEST:
            dt,cm=item(w,a,b,u,'direct')
            mt,cm2=item(w,a,b,u,'make')
            jt,jm=item(w,a,b,u,'joint')
            assert cm==cm2
            dev.append(dict(word=w,group='dev',test=tag,cm=cm,jm=jm,direct=dt,make=mt,joint=jt))
        for b,u in SOLO:
            t,sm=item(w,None,b,u,'solo')
            dev.append(dict(word=w,group='dev',test='S',sm=sm,solo=t))
    old=read(DATA/'tests.json')
    dev.extend(r for r in old if r['word'] in PURE+M)
    raw=[]
    n=collections.Counter()
    for line in (DATA/'background.jsonl').read_text(encoding='utf8').splitlines():
        i,t,q=json.loads(line)
        if q and q[3] in DEV:continue
        if not q and m.LEAK.search(t):continue
        assert not m.LEAK.search(t)
        rank=None
        if q and q[-1]=='cause':
            w=q[3]
            rank=n[w];n[w]+=1
            if w in M and rank>=64:continue
        raw.append((i,t,q,rank))
    assert set(n)==set(PURE+ALTS+M) and set(n.values())=={512}
    order={w:random.Random(1871+j).sample(range(512),512) for j,w in enumerate(ALTS)}
    for c,limit in RATES.items():
        root=config(c)
        if (root/'base').exists():raise RuntimeError('Already started')
        for folder in ['dev','test']: (root/folder).mkdir(exist_ok=True,parents=True)
        dump(net.DATA/'tests.json',dev)
        dump(root/'test'/'tests.json',[r for r in old if r['word'] in F])
        dump(net.DATA/'vocab.json',dict(surface=net.SURFACE,semantic=net.SEM))
        p=net.DATA/'background.jsonl'
        info=collections.Counter()
        with p.open('w',encoding='utf8') as out:
            for i,t,q,j in raw:
                if j is not None:
                    w=q[3]
                    form='make' if w in M or (w in ALTS and order[w][j]<limit) else 'direct'
                    i=ids[form];t,q=item(w,*q[:3],form)
                    info[form]+=1
                z='controlled' if q else 'natural'
                info[z]+=1;info[z+'_words']+=len(t.split())
                out.write(json.dumps([i,t,q])+'\n')
        assert info['direct']==11776-limit*16 and info['make']==640+limit*16
        dump(net.DATA/'manifest.json',dict(**info,sha=sha(p),parent=sha(DATA/'background.jsonl'),plan=sha(HERE/'PLAN.md')))
        print(c,info,flush=True)
def events(seq,seed):
    rng=random.Random(25000+seed)
    solo=rng.sample(TRAIN,16)+rng.sample(TRAIN,16)
    joint=rng.sample(JOINT,64)
    pool=[i for i,(sz,rs) in enumerate(seq[:-128]) if 32<=sz<=96 and len(rs)>35]
    out={}
    for j in range(96):
        idx=pool[round((j+.5)*len(pool)/96)] if j<95 else len(seq)-129
        k='solo' if j%3==0 else 'joint'
        triple=solo.pop() if k=='solo' else joint.pop()
        out[idx]=[item(w,*triple,k) for w in m.F]
    assert len(out)==96 and not solo+joint
    return out
def base(bg,c,seed):
    root=config(c)
    folder=root/'base'/str(seed)
    if (folder/'done.json').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    seq=net.schedule(bg,seed)
    inject=events(seq,seed)
    dump(folder/'observed.json',inject)
    net.cool(76)
    obj,opt,sc=net.setup(seed)
    ls=[]
    print('START',c,seed,len(seq),time.asctime(),flush=True)
    for i,(sz,rs) in enumerate(seq):
        if i%200==199:net.cool()
        if i in inject:
            sz=max(sz,32)
            rs=rs+[net.encode(*r) for r in inject[i]]
        rate=.0007*min((i+1)/180,1)*(.35+.65*.5*(1+math.cos(math.pi*i/len(seq))))
        ls.append(net.update(obj,opt,sc,*net.batch(rs,sz),rate))
        if i==max(inject):
            net.evaluate(obj,folder,0)
            torch.save(obj.state_dict(),folder/'immediate.pt')
        if i==max(inject)+128:break
    net.evaluate(obj,folder,128)
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==len(ls)==max(inject)+129
    ck=folder/'origin.pt'
    torch.save((obj.state_dict(),opt.state_dict(),sc.state_dict()),ck)
    dump(folder/'done.json',dict(seed=seed,steps=len(ls),parameters=sum(v.numel() for v in obj.parameters()),
         loss=loss,history=sha(folder/'observed.json'),background=sha(net.DATA/'background.jsonl'),origin=sha(ck)))
    print('DONE',c,seed,time.asctime(),flush=True)
def train():
    for c in RATES:
        config(c)
        bg=net.background()
        for seed in SEEDS:base(bg,c,seed)
        del bg
if __name__=='__main__':
    for op in sys.argv[1:]:{'prepare':prepare,'train':train}[op]()
