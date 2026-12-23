"""Exploratory Rescorla-Wagner diagnostic on the controlled meaning/form subset.

Outcome coding by the researcher: bare, +s, other. Raw natural text not used.
The equations make the regular response independent of which nonregular
outcome is rewarded. We only need to track its strength. No negative examples.
"""
from design import *
from analyze import split,write,aggregate
import random,math
from collections import defaultdict

def batches(seed):
    sizes=defaultdict(list)
    for src,t,m in read(BASE/'data/background.jsonl'):
        pref=(5+3*len(m[2])) if m else 1
        val=None
        if src.startswith('rewrite:'):
            _,w,n=m[2][-1]
            assert pmap[w] in t if n=='PL' else w in t
            val=(w,n)
        sizes[math.ceil((len(t)+pref)/16)*16].append(val)
    rng=random.Random(seed)
    plan=[]
    for size,x in sizes.items():
        rng.shuffle(x)
        count=4096//size
        plan.extend([a for a in x[j:j+count] if a] for j in range(0,len(x),count))
    rng.shuffle(plan)
    assert len(plan)==2495 and sum(map(len,plan))==38664
    return plan

def simulate(plan,folder):
    extra=defaultdict(list)
    for i,ix,w,n,t,m in json.loads((folder/'history.json').read_text()):
        extra[i].append((w,n))
    info=json.loads((folder/'done.json').read_text())
    records=[]
    for bind in [False,True]:
        def cues(w,n):
            return ['intercept',w,n]+([(w,n)] if bind else [])
        for rate in [.01,.05]:
            weights=defaultdict(float)
            def prediction(features):return sum(weights[x] for x in features)
            for i,background in enumerate(plan):
                for w,n in background+extra[i]:
                    features=cues(w,n)
                    target=float(n=='PL' and pmap[w]==w+'s')
                    update=rate*(target-prediction(features))
                    for x in features:weights[x]+=update
            for w,arm in info['arms'].items():
                records.append(dict(seed=info['seed'],version=info['version'],word=w,arm=arm,
                  binding=bind,rate=rate,strength=prediction(cues(w,'PL'))))
    return records
def main():
    results=[]
    for s in (131,167,211):
        plan=batches(s)
        for v in range(4):
            folder=ROOT/f'runs/M_{s}_{v}'
            if (folder/'done.json').exists():results+=simulate(plan,folder)
    assert len(results)==192
    write('linear_strength.csv',results)
    r=[]
    for meta,rs in split(results,['binding','rate','seed','word']):
        # Reverse contrast direction. Less +s activation corresponds to greater suppression.
        d={x['arm']:x['strength'] for x in rs}
        r.append(dict(**meta,PE=d['E']-d['P'],PB=d['B']-d['P'],EB=d['B']-d['E']))
    table=aggregate(r,['binding','rate'],['PE','PB','EB'])
    write('linear_means.csv',table);print(table)
if __name__=='__main__':main()
