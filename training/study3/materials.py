"""Controlled English with the same stem after modals and after make."""
import sys,json,random,re,collections,itertools,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
CACHE=ROOT.parent/'phase0'/'cache'/'clean.jsonl'
SEEDS=[631,673,727]
T='laugh giggle smile grin cry blush sneeze chuckle'.split()
H='move stop turn shake'.split()
F=T+H
D='wake roll rock swing spin bounce change improve heal hurt burn dry cool warm slow tire relax freeze hide drop start bend stretch slide tip'.split()
M='yawn cough shiver tremble weep gasp sigh frown nod flinch'.split()
NAMES='sam ben tom jack alex kate lily sophie max anna jane lucy paul joe sara rose adam emma mary dan henry zoe nina leo'.split()
MOD='will can might could'.split()
V=T+H+D+M
WORDS=V+NAMES+MOD+['make','and']
assert len(WORDS)==len(set(WORDS))
# Include inflections, irregulars and related forms. Extra matches discarded conservatively.
families=['laugh','giggl','smil','grin','cry','crie','blush','sneez','chuckl','mov','stop','turn','shak','shook','shak','shaken']
LEAK=re.compile('|'.join(families))
TRAIN=[(NAMES[i],NAMES[4+j],MOD[(i+j)%4]) for i,j in itertools.product(range(4),repeat=2)]
TEST=[('A',NAMES[8+i],NAMES[4+j],MOD[(i+j)%4]) for i in range(4) for j in (i,(i+1)%4)]
TEST+=[('B',NAMES[i],NAMES[12+j],MOD[(i+j)%4]) for i in range(4) for j in (i,(i+1)%4)]
SOLO=[(NAMES[12+i],m) for i in range(4) for m in MOD]
def item(w,a,b,m,k):
    if k=='solo':return [f'{b} {m} {w}.',[None,b,m,w,'single']]
    t={'joint':f'{a} and {b} {m} {w}.','direct':f'{a} {m} {w} {b}.','make':f'{a} {m} make {b} {w}.'}[k]
    return [t,[a,b,m,w,'joint' if k=='joint' else 'cause']]
def category(w):return 'target' if w in T else 'held' if w in H else 'direct' if w in D else 'make'
def dump(p,x):p.write_text(json.dumps(x,indent=1),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def prepare():
    DATA.mkdir(exist_ok=True)
    pool=[json.loads(s) for s in CACHE.read_text(encoding='utf8').splitlines()]
    raw=dict(pool)
    anchors={'make':'aochildes:13486:2','direct':'aochildes:1523:4','solo':'aochildes:12533:0','joint':'cbt:10980:0'}
    dump(DATA/'anchors.json',{k:[i,raw[i]] for k,i in anchors.items()})
    # These are pattern matches before removal, not automatically annotated events.
    pattern=re.compile(r'\b(?:make|made|makes|making) (?:(?:the|a|an|my|your|her|his|our|their) )?[a-z]+ ('+'|'.join(F)+r')\b')
    hits=[dict(id=i,word=h[1],text=t) for i,t in pool for h in pattern.finditer(t)]
    save(DATA/'matches.csv',hits)
    counts=collections.Counter(r['word'] for r in hits)
    tokens=collections.Counter(re.findall('[a-z]+','\n'.join(t for i,t in pool)))
    save(DATA/'inventory.csv',[dict(word=w,base_tokens=tokens[w],make_candidates=counts[w]) for w in F])
    rows=[];rng=random.Random(902);early=0
    pairs=[(a,b,m) for a in NAMES for b in NAMES if a!=b for m in MOD]
    for w in D+M:
        for b,m in itertools.product(NAMES,MOD):
            rows.append([anchors['solo'],*item(w,None,b,m,'solo')])
        for a,b,m in rng.sample(pairs,512):
            for k in ('joint','make' if w in M else 'direct'):
                rows.append([anchors[k],*item(w,a,b,m,k)])
    n_gen=len(rows);n=sum(len(t.split()) for _,t,_ in rows);gwords=n
    assert not any(LEAK.search(t) for i,t,m in rows)
    seen={t for _,t,_ in rows}
    for i,t in pool:
        if n>=1500000:break
        if LEAK.search(t) or t in seen:continue
        rows.append([i,t,None]);n+=len(t.split())
    assert n>=1500000
    p=DATA/'background.jsonl'
    with p.open('w',encoding='utf8') as out:
        for r in rows:out.write(json.dumps(r)+'\n')
    assert len(set(TRAIN))==16 and not set(TRAIN)&{r[1:] for r in TEST}
    for dim in (0,1,2):assert sorted(collections.Counter(r[dim] for r in TRAIN).values())==[4]*4
    dump(DATA/'training.json',{w:[{k:item(w,*f,k) for k in ['solo','joint','make']} for f in TRAIN] for w in F})
    probes=[]
    for w in V:
        for tag,a,b,m in (TEST if w in F else TEST[:4]):
            dt,cm=item(w,a,b,m,'direct');mt,cm2=item(w,a,b,m,'make');jt,jm=item(w,a,b,m,'joint')
            assert cm==cm2 and cm[:-1]==jm[:-1]
            probes.append(dict(word=w,group=category(w),test=tag,cm=cm,jm=jm,direct=dt,make=mt,joint=jt))
        for b,m in (SOLO if w in F else SOLO[:4]):
            t,sm=item(w,None,b,m,'solo')
            probes.append(dict(word=w,group=category(w),test='S',sm=sm,solo=t))
    dump(DATA/'tests.json',probes)
    info=dict(pool=len(pool),natural=len(rows)-n_gen,natural_words=n-gwords,generated=n_gen,generated_words=gwords,
        all_words=n,direct_types=len(D),make_types=len(M),test_rows=len(probes),hits=dict(counts),
        sha=sha(p),clean_sha=sha(CACHE))
    dump(DATA/'manifest.json',info);print(info)
if __name__=='__main__':prepare()
