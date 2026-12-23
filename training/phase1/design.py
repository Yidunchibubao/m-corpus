from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'phase0'
sys.path.insert(0,str(BASE))
from build import sent,vt,words,reg,irr,pmap,agents,read
from itertools import product
import json,hashlib
from contextlib import contextmanager
@contextmanager
def cwd():
    home=Path.cwd()
    try:
        os.chdir(BASE)
        yield
    finally:
        os.chdir(home)
def frames(stage):
    # Training actors, A actors, training verbs, B verbs.
    if stage=='check':return agents[4:8],agents[:4],vt[2:],vt[:2]
    return agents[8:],agents[4:8],[vt[i] for i in [4,5,0,1]],vt[2:4]
def make(stage):
    a,h,v,u=frames(stage)
    pairs=list(product(a,v))
    tests=[]; critical={}
    old={r['prefix'] for r in read(BASE/'data/tests.jsonl') if r['group']=='irregular' and r['test']!='C'}
    for w in words+reg[:12]+list(irr):
        if w in words:
            critical[w]=[]
            for person,verb in pairs:
                t,m,_=sent(person,verb,w,'SG')
                pt,pm,_=sent(person,verb,w,'PL')
                critical[w].append(dict(sg=t,m=m,pl=pt,pm=pm))
        # A: new actor, B: new predicate. Exclude earlier test prefixes.
        groups={'A':list(product(h,v[:2])), 'B':list(product(a,u)),
                'C':[(None,'appeared'),(None,'disappeared')]}
        if w not in words:groups={'A':groups['A'][:4]}
        for cat,items in groups.items():
            for actor,pred in items:
                assert (actor,pred) not in pairs
                for explicit,num in product((False,True),('SG','PL')):
                    t,m,p=sent(actor,pred,w,num,explicit)
                    if w in words and cat!='C' and p in old:continue
                    tests.append(dict(word=w,group='irregular' if w in words[:4] else 'control' if w in words else 'positive',
                       test=cat,explicit=explicit,num=num,prefix=p,m=m,expected=w if num=='SG' else pmap[w],
                       regular=w+'s',boundary='.' if actor else ' '))
    return critical,tests
if __name__=='__main__':
    for stage in ['check','main']:
        crit,tests=make(stage)
        print(stage,len(tests),[sum(t['word']=='child' and t['test']==k and not t['explicit'] and t['num']=='SG' for t in tests) for k in 'ABC'])
        (ROOT/f'{stage}_materials.json').write_text(json.dumps(dict(training=crit,tests=tests),indent=1))
