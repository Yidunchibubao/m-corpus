from materials import *
import statistics as st,math
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rs):save(OUT/(name+'.csv'),rs)
def group(rs,keys):
    data=collections.defaultdict(list)
    for r in rs:data[tuple(r[k] for k in keys)].append(r)
    for k,items in sorted(data.items()):yield dict(zip(keys,k)),items
def agg(rows,keys,met):
    return [dict(**label,**{k:st.mean(r[k] for r in rs) for k in met}) for label,rs in group(rows,keys)]
def checked(p,d):
    rs=table(p/f'test{d}.csv')
    tests=read(DATA/'tests.json')
    assert len(rs)==sum(1 if t['test']=='S' else 3 for t in tests)
    for r in rs:
        t=tests[int(r['id'])]
        assert all(r[k]==t[k] for k in ['word','group','test'])
        assert r['raw'].startswith(r['prefix'])
        assert r['decision']==next((k for k in ['direct','make','joint','solo'] if k in t and r['raw'].startswith(t[k])),'other')
        for k in ('direct','make','joint','solo'):
            n=r[k+'_nll']
            if n:assert math.isfinite(float(n)) and float(n)>=0
    return rs
def metrics(rs):
    a,b,c,s=[[r for r in rs if r['prompt']==q] for q in ['cause','open','joint','solo']]
    assert len(a)==len(b)==len(c)>0 and len(s)>0
    assert all(x['id']==y['id']==z['id'] and y['prefix']==z['prefix'] for x,y,z in zip(a,b,c))
    def rate(sub,k):return st.mean(int(r['decision']==k) for r in sub)
    def cost(sub,k):return st.mean(float(r[k+'_nll']) for r in sub)
    def prob(sub,k):return st.mean(math.exp(-float(r[k+'_nll'])) for r in sub)
    return dict(direct=rate(a,'direct'),make=rate(a,'make'),other=rate(a,'other'),S=cost(a,'direct'),
      make_cost=cost(a,'make'),p_direct=prob(a,'direct'),p_make=prob(a,'make'),solo=rate(s,'solo'),solo_cost=cost(s,'solo'),
      open_direct=rate(b,'direct'),open_make=rate(b,'make'),open_joint=rate(b,'joint'),open_other=rate(b,'other'),
      open_S=cost(b,'direct'),joint=rate(c,'joint'),joint_make=rate(c,'make'),
      pair=st.mean(x['decision']=='make' and y['decision']=='joint' for x,y in zip(b,c)),
      switch=(cost(b,'joint')-cost(b,'make'))-(cost(c,'joint')-cost(c,'make')))
def base_report():
    out=[]
    for seed in SEEDS:
        p=ROOT/'base'/str(seed)
        cfg=read(p/'done.json')
        assert cfg['history']==sha(p/'observed.json') and cfg['background']==read(DATA/'manifest.json')['sha']
        log=read(p/'observed.json')
        assert len(log)==32
        for w in F:
            assert sorted(t for rows in log.values() for t,m in rows if m[3]==w)==sorted([item(w,*f,'solo')[0] for f in TRAIN]*2)
        for label,rs in group(checked(p,0),['group','word']):out.append(dict(seed=seed,**label,**metrics(rs)))
    write('base_cells',out)
    met=list(out[0])[3:]
    for label,keys in [('groups',['group']),('seeds',['group','seed']),('words',['group','word'])]:
        write('base_'+label,agg(out,keys,met))
    tests=[]
    for seed in SEEDS+['all']:
        sub=[r for r in out if seed=='all' or r['seed']==seed]
        t={r['group']:r for r in agg(sub,['group'],met)}
        n=len({r['word'] for r in sub if r['group']=='target' and r['direct']>0})
        m=dict(solo=t['target']['solo'],direct=t['target']['direct'],items=n,transfer=t['held']['direct'],
           trained_direct=t['direct']['direct'],trained_make=t['make']['make'])
        tests.append(dict(seed=seed,**m,passed=all(x>=y for x,y in zip(m.values(),(.75,.15,4,.40,.75,.75),strict=True))))
    write('baseline',tests)
    print(tests[-1])
    return tests[-1]['passed']
if __name__=='__main__':base_report()
