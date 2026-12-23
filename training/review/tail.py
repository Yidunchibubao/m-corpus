"""Read-only reconstruction of the original batch sequence. No optimization."""
from pathlib import Path
import sys, json, math, re, csv
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'study3'/'variety'))
import mixed as m
from collections import defaultdict, Counter
bg=defaultdict(list)
manifest=m.read(m.DEST/'manifest.json')
assert m.sha(m.SOURCE/'train.py')==manifest['source']
assert m.sha(m.DATASET/'background.jsonl')==manifest['bg']
with (m.DATASET/'background.jsonl').open(encoding='utf-8') as f:
    for row in f:
        _,t,q=json.loads(row)
        x,_=m.net.encode(t,q)
        sz=16*math.ceil(len(x)/16)
        cat=('make' if ' make ' in t else 'direct') if q and q[4]=='cause' else ('other' if q else ('natural_make' if re.search(r'\bmake\b',t) else 'natural'))
        bg[sz].append(cat)
assert Counter(v for batch in bg.values() for v in batch)['make']==768
out=[]
for s in m.RUNS:
    seq=m.net.schedule(bg,s)
    assert len(seq)==2220
    for r in 'AB':
        folder=m.DEST/r/'base'/str(s)
        done=m.read(folder/'done.json')
        assert done['background']==manifest['bg'] and done['steps']==len(seq) and done['history']==m.sha(folder/'observed.json')
        assert max(map(int,m.read(folder/'observed.json')))==len(seq)-129
    for i,(_,batch) in enumerate(seq[-128:],len(seq)-128):
        rate=.0007*(.35+.65*.5*(1+math.cos(math.pi*i/len(seq))))
        ct=Counter(batch)
        out.append(dict(seed=s,step=i+1,lr=rate,n=len(batch),**{k:ct[k] for k in ['make','direct','natural_make','natural','other']}))
    for win in [128,32,16]:
        rows=out[-win:]
        print(s,win,{k:sum(r[k] for r in rows) for k in ['n','make','direct','natural_make']},'max_make',max(r['make'] for r in rows))
print(out[0]['lr'],out[-1]['lr'])
with (here/'delay_batches.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
