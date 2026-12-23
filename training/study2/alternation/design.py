from pathlib import Path
import sys, random, itertools, json, collections
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from materials import TRAIN,SEEDS,DUAL,TARGET,HOLD,FOCUS,row
ARMS=['M16','MixA','R16','MixB']
def design(seed,v):
    roles={w:'H' for w in HOLD}
    for words,names in [(DUAL,ARMS),(TARGET,['P','E','B1','B2'])]:
        for i,w in enumerate(words):roles[w]=names[(i+v)%4]
    order=random.Random(seed+10700).sample(range(16),16)
    options=[]
    for pairs in itertools.product(list(itertools.combinations(range(4),2)),repeat=4):
        ix=[i*4+j for i,p in enumerate(pairs) for j in p]
        if 15 not in ix:continue
        frames=[TRAIN[order[k]] for k in ix]
        if all(sorted(collections.Counter(t[j] for t in frames).values())==[2]*4 for j in (0,1)):
            options.append(ix)
    assert options
    pick=random.Random(seed+4600).choice(options)
    events={}
    for k in range(32):
        shared=k%2==1
        f=order[(k//2+8*shared)%16]
        rows=[]
        for w in FOCUS:
            arm=roles[w]
            if not shared and arm in ['B1','B2','H']:continue
            if shared or arm=='E':kind='base'
            elif arm in ['M16','P']:kind='more'
            elif arm=='R16':kind='er'
            else:kind='er' if (k//2 in pick)==(arm=='MixA') else 'more'
            t,m=row(w,*TRAIN[f],kind)
            rows.append(dict(word=w,frame=f,kind=kind,text=t,m=m))
        events[(k+1)*8]=rows
    return roles,events
if __name__=='__main__':
    for seed in SEEDS:
        roles,events=design(seed,0)
        print(seed,roles, [r['frame'] for rows in events.values() for r in rows if roles[r['word']]=='MixA' and r['kind']=='er'])
