"""Run prepare, train, then review.py dev, then unlock and review.py all."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import materials as m
from materials import *
DEV='awaken hurry trip drown'.split()
ALT='wake roll rock swing spin bounce slow relax'.split()
CONDITIONS=['fixed','mixed']
m.F=F+DEV
m.V=V+DEV
m.WORDS=WORDS+DEV
m.LEAK=re.compile(LEAK.pattern+'|awaken|hurri|hurry|trip|drown')
import model as net
import assess
import torch
def config(c,panel='dev'):
    net.ROOT=HERE/c
    net.DATA=assess.DATA=net.ROOT/panel
    return net.ROOT
def prepare():
    assert sha(DATA/'background.jsonl')==read(DATA/'manifest.json')['sha']
    tags={k:v[0] for k,v in read(DATA/'anchors.json').items()}
    raw=[json.loads(s) for s in (DATA/'background.jsonl').read_text(encoding='utf8').splitlines()]
    raw=[r for r in raw if not m.LEAK.search(r[1])]
    triples=[mr[:3] for i,t,mr in raw if mr and mr[3]==ALT[0] and mr[4]=='cause']
    assert len(triples)==len(set(map(tuple,triples)))==512
    rotate=random.Random(82493).sample(list(range(8))*64,512)
    old=read(DATA/'tests.json')
    dev=[]
    for w in DEV:
        for tag,a,b,modal in TEST:
            dt,cm=item(w,a,b,modal,'direct')
            mt,cm2=item(w,a,b,modal,'make')
            jt,jm=item(w,a,b,modal,'joint')
            assert cm==cm2 and cm[:-1]==jm[:-1]
            dev.append(dict(word=w,group='dev',test=tag,cm=cm,jm=jm,direct=dt,make=mt,joint=jt))
        for b,modal in SOLO:
            t,sm=item(w,None,b,modal,'solo')
            dev.append(dict(word=w,group='dev',test='S',sm=sm,solo=t))
    dev.extend(r for r in old if r['word'] not in F+ALT)
    dev.extend(dict(r,group='alternating') for r in old if r['word'] in ALT)
    for c in CONDITIONS:
        home=config(c)
        (home/'test').mkdir(exist_ok=True,parents=True)
        net.DATA.mkdir(exist_ok=True)
        dump(net.DATA/'tests.json',dev)
        dump(home/'test'/'tests.json',[r for r in old if r['word'] in F])
        j=collections.Counter()
        n=collections.Counter()
        p=net.DATA/'background.jsonl'
        if (home/'base').exists():raise RuntimeError('Existing models')
        with p.open('w',encoding='utf8') as out:
            for i,t,mr in raw:
                if mr and mr[3] in ALT and mr[-1]!='single':
                    w=mr[3]
                    k=j[w,mr[-1]]
                    j[w,mr[-1]]+=1
                    form='joint' if mr[-1]=='joint' else ('make' if ALT.index(w)==(7 if c=='fixed' else rotate[k]) else 'direct')
                    t,mr=item(w,*triples[k],form)
                    i=tags[form]
                if mr:
                    assert mr[3] not in m.F
                    n['generated']+=1
                    n['generated_words']+=len(t.split())
                    if mr[-1]=='cause':n['make' if ' make ' in t else 'direct']+=1
                else:
                    n['natural']+=1
                    n['natural_words']+=len(t.split())
                out.write(json.dumps([i,t,mr])+'\n')
        assert set(j.values())=={512} and len(j)==16
        print(c,n)
        dump(net.DATA/'manifest.json',dict(**n,sha=sha(p),parent=sha(DATA/'background.jsonl'),plan=sha(HERE/'PLAN.md')))
        dump(net.DATA/'vocab.json',dict(surface=net.SURFACE,semantic=net.SEM))
def train():
    for c in CONDITIONS[::-1]:
        config(c)
        print('Training',c,flush=True)
        bg=net.background()
        for seed in SEEDS:net.base(bg,seed)
        del bg
def unlock():
    assert (HERE/'dev_seeds.csv').exists()
    for c in CONDITIONS:
        root=config(c,'test')
        for seed in SEEDS:
            p=root/'test'/str(seed)
            p.mkdir(exist_ok=True)
            obj=net.setup(seed)[0]
            obj.load_state_dict(torch.load(root/'base'/str(seed)/'origin.pt',map_location='cpu',weights_only=True)[0])
            net.evaluate(obj,p)
if __name__=='__main__':
    for op in sys.argv[1:]:{'prepare':prepare,'train':train,'unlock':unlock}[op]()
