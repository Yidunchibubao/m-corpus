"""Audits and fixed baseline checks for the two tokenizations. No GPU needed."""
from materials import *
import statistics as st,math
RESULT=ROOT/'results'
RESULT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,data):
    with (RESULT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def group(rows,keys):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    for k,v in sorted(d.items()):yield dict(zip(keys,k)),v
def means(rows,keys,met):
    return [dict(**m,**{k:st.mean(r[k] for r in rs) for k in met}) for m,rs in group(rows,keys)]
def checked(p):
    rs=table(p)
    tests=read(DATA/'tests.json')
    for r,t in zip(rs,tests,strict=True):
        assert all(r[k]==t[k] for k in ('group','word','test','prefix'))
        assert int(r['degree'])==t['m'][-1] and r['group']==cls(r['word'])
        assert all(math.isfinite(float(r[k+'_nll'])) for k in ['base','er','stem','more','gate'])
        assert r['category']==next((k for k in ['base','more','er'] if form(r['word'],k)==r['response']),'other')
        if r['word'] in FOCUS:
            assert tuple(t['m'][:2]) not in TRAIN
    return rs
def metrics(rs):
    a,b=[[r for r in rs if r['degree']==str(i)] for i in [0,1]]
    assert len(a)==len(b)>0
    assert all(x['prefix']==y['prefix'] and x['word']==y['word'] for x,y in zip(a,b))
    def rate(data,kind):return st.mean(r['category']==kind for r in data)
    def score(k,data=b):return st.mean(float(r[k+'_nll']) for r in data)
    return dict(base=rate(a,'base'),er=rate(b,'er'),more=rate(b,'more'),fallback=rate(b,'base'),other=rate(b,'other'),
        pair=st.mean(x['category']=='base' and y['category']=='more' for x,y in zip(a,b)),
        either=st.mean(y['category'] in ('er','more') for y in b),
        S=score('er'),stem=score('stem'),suffix=(score('er')-score('stem') if all(er(r['word']).startswith(r['word']) for r in b) else None),
        double=st.mean(r['response']=='more '+er(r['word']) for r in b),
        more_cost=score('more'),gate=score('gate'),base_cost=score('base',a),
        gate_prob=st.mean(math.exp(-float(r['gate_nll'])) for r in b),
        exact_er=st.mean(r['raw'].startswith(form(r['word'],'er')+'.') for r in b),
        exact_more=st.mean(r['raw'].startswith(form(r['word'],'more')+'.') for r in b))
def assess(rows):
    agg={m['group']:metrics(rs) for m,rs in group(rows,['group'])}
    hit=len({r['word'] for r in rows if r['group']=='target' and r['category']=='er' and r['degree']=='1'})
    q=dict(target_base=agg['target']['base'],target_er=agg['target']['er'],items=hit,
           held_er=agg['held']['er'],trained_er=agg['trained_er']['er'],trained_more=agg['trained_more']['more'])
    q['passed']=all(x>=cut for x,cut in zip(q.values(),(.75,.15,4,.40,.75,.75),strict=True))
    return q
def analyze(kind):
    home=ROOT if kind=='char' else ROOT/'morph'
    rows=[];checks=[]
    for seed in SEEDS:
        path=home/'base'/str(seed)
        done=read(path/'done.json')
        assert done['bg_sha']==read(DATA/'meta.json')['background_sha'] and done['history_sha']==sha(path/'observed.json')
        log=read(path/'observed.json')
        assert len(log)==32
        if kind=='morph':assert log==read(ROOT/'base'/str(seed)/'observed.json')
        for w in FOCUS:
            obs=[t for batch in log.values() for t,m in batch if m[2]==w and m[-1]==0]
            assert sorted(obs)==sorted([row(w,a,v,'base')[0] for a,v in TRAIN]*2)
        rs=checked(path/'test0.csv')
        checks.append(dict(model=kind,seed=seed,**assess(rs)))
        rows.extend([dict(seed=seed,**r) for r in rs])
    checks.append(dict(model=kind,seed='all',**assess(rows)))
    save(kind+'_checks',checks)
    for label,keys in [('groups',['group']),('words',['group','word']),('seeds',['seed','group']),('probes',['group','test'])]:
        save(kind+'_'+label,[dict(**m,**metrics(rs)) for m,rs in group(rows,keys)])
    errors=[]
    for m,rs in group([r for r in rows if r['group']=='target' and r['degree']=='1'],['word']):
        for out,count in collections.Counter(r['response'] for r in rs).most_common():
            errors.append(dict(**m,response=out,count=count))
    save(kind+'_outputs',errors)
    print(checks[-1])
    return checks[-1]
if __name__=='__main__':
    analyze('char')
    if all((ROOT/'morph'/'base'/str(seed)/'done.json').exists() for seed in SEEDS):analyze('morph')
