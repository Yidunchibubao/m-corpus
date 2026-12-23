"""Study 2. Build immutable training and test materials from the local clean pool."""
from pathlib import Path
from itertools import product
import csv,hashlib,random,collections,re,json
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
CACHE=ROOT.parent/'phase0'/'cache'/'clean.jsonl'
TARGET='careful helpful cheerful thoughtful hopeful playful peaceful graceful'.split()
DUAL='clever pleasant gentle polite'.split()
HOLD='strong tall kind calm'.split()
FOCUS=TARGET+DUAL+HOLD
# Background comparatives taught as positive instances, not judgments of exclusivity.
ER='old young short weak smart bright quick slow bold brave wise nice fair warm cold cool sweet soft loud proud poor rich sharp tough fast lean light dark smooth strange clean great neat stern shy wild keen free rude cute pale fine safe close rude mild weak fresh rare stiff cheap mean rough high slim thin big sad glad fit fat mad wet hot red dull blunt plain small shy slow large late young strict'.split()
ER=list(dict.fromkeys(ER))
AN='patient honest famous nervous anxious cautious active eager serious popular curious loyal certain tired aware relaxed confident talented generous excited intelligent creative successful carefulness ambitious skillful respectful sensitive energetic mature reliable powerful peacefulness grateful faithful'.split()
AN=[w for w in AN if not w.endswith('ness')]
BOTH='quiet friendly happy healthy wealthy lovely silly pretty funny lucky lazy angry busy hungry noisy tidy'.split()
# Only use productive -ier forms for this part of the scaffold.
ER+=BOTH
ACT='teacher farmer painter nurse driver student baker sailor artist doctor visitor journalist singer pilot writer dancer cook guard soldier sister brother mother father boy girl player coach neighbor captain worker actor musician'.split()
V={'was':'gutenberg:11978:3','is':'aochildes:13346:1','looked':'gutenberg:10508:1','seemed':'gutenberg:16029:2',
   'looks':'aochildes:290:0','seems':'cbt:11108:1'}
TRAIN=list(product(ACT[:4],list(V)[:4]))
TEST=[('A',a,v) for a,v in product(ACT[4:8],list(V)[:2])]+[('B',a,v) for a,v in product(ACT[:4],list(V)[4:])]
WORDS=ER+AN+FOCUS
SEEDS=[503,547,593]
def cls(w):
    return next(k for k,seq in [('target',TARGET),('dual',DUAL),('held',HOLD),('trained_er',ER),('trained_more',AN)] if w in seq)
def er(w):
    if w in ('slim','thin','big','sad','fit','fat','mad','wet','hot','red'):return w+w[-1]+'er'
    if w.endswith('y') and w!='shy':return w[:-1]+'ier'
    return w+('r' if w.endswith('e') else 'er')
# Exclude even substring hits, including derived and doubled spelling variants.
LEAK=re.compile('|'.join(FOCUS+[er(w) for w in FOCUS]+['gentl','polit','cheerfull','strongest','strength','pleasan','helpless','helpful','thoughtless','careless','graceless','hopeful','hopeless','playful','playfulness']))
def pref(a,v):return 'the '+a+' '+v+' '
def form(w,k):return {'base':w,'er':er(w),'more':'more '+w}[k]
def row(w,a,v,k,flip=False):
    return [pref(a,v)+form(w,k)+'.',[a,v,w,int((k!='base')^flip)]]
def dump(p,d):p.write_text(json.dumps(d,indent=1),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
    DATA.mkdir(exist_ok=True)
    assert len(set(WORDS))==len(WORDS)
    assert not set(TRAIN)&{(a,v) for _,a,v in TEST}
    assert not any(LEAK.search(x) for x in ACT+list(V)+ER+AN+[er(w) for w in ER])
    pool=[json.loads(s) for s in CACHE.read_text(encoding='utf8').splitlines()]
    raw=dict(pool)
    for v,i in V.items():assert ' '+v+' ' in raw[i]
    dump(DATA/'anchors.json',{v:[i,raw[i]] for v,i in V.items()})
    text='\n'.join(t for i,t in pool)
    tokens=collections.Counter(re.findall(r'[a-z]+',text))
    more=collections.Counter(re.findall(r'\bmore ([a-z]+)\b',text))
    with (DATA/'inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f);out.writerow(['word','group','synthetic','lemma_form_tokens','more_bigrams','synthetic_tokens'])
        for w in FOCUS:out.writerow([w,cls(w),er(w),tokens[w],more[w],tokens[er(w)]])
    rows=[];n=0
    for w in ER+AN:
        for a,v in product(ACT,V):
            for k in ['base','er' if w in ER else 'more']:
                t,m=row(w,a,v,k)
                assert not LEAK.search(t)
                rows.append(['rewrite:'+V[v],t,m]);n+=len(t.split())
    ngen=len(rows);wgen=n
    used={t for _,t,_ in rows}
    for i,t in pool:
        if n>=1500000:break
        if LEAK.search(t) or t in used:continue
        rows.append([i,t,None]);n+=len(t.split())
    assert n>=1500000
    p=DATA/'background.jsonl'
    with p.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    tests=[]
    for w in WORDS:
        for tag,a,v in TEST:
            if w not in FOCUS and (tag!='A' or a!=ACT[4]):continue
            for degree in (0,1):
                tests.append(dict(group=cls(w),word=w,test=tag,prefix=pref(a,v),m=[a,v,w,degree]))
    dump(DATA/'tests.json',tests)
    dump(DATA/'frameworks.json',{w:[dict(frame=j,source=V[v],base=row(w,a,v,'base'),more=row(w,a,v,'more')) for j,(a,v) in enumerate(TRAIN)] for w in FOCUS})
    counts=dict(raw_pool=len(pool),natural=len(rows)-ngen,generated=ngen,natural_words=n-wgen,generated_words=wgen,
        words=n,er_types=len(ER),more_types=len(AN),leak=0,tests=len(tests),clean_sha=sha(CACHE),background_sha=sha(p))
    dump(DATA/'meta.json',counts)
    print(counts)
if __name__=='__main__':build()
