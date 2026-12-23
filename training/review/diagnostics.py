"""Post-hoc diagnostic summaries. No model fitting or phase-output edits."""
import csv,json,re,itertools
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
dest=Path(__file__).resolve().parent
src=dest.parent
def read(path):
    with open(src/path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with open(dest/(name+'.csv'),'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(rows,key):return mean(float(r[key]) for r in rows)
records=defaultdict(dict)
for r in read('phase3/results/matched_outputs.csv'):
    if r['delay']!='256':continue
    key='noun',r['seed'],r['word'],r['context']
    assert key not in records
    for role in 'PX':
        records[key][role]=dict(category={'plural':'correct','regularized':'err','singular':'base','other':'other'}[r[role]])
for trial,folder in [('adj16','runs'),('adj4','low')]:
    for path in sorted((src/'study2/morph'/folder).glob('*/test128.csv')):
        cfg=json.loads((path.parent/'done.json').read_text())
        pairs=defaultdict(dict)
        for r in read(path):
            if r['group']!='target':continue
            role=cfg['roles'][r['word']]
            if role not in ('P','X'):continue
            key=trial,str(cfg['seed']),r['word'],r['prefix']
            assert r['degree'] not in pairs[key]
            pairs[key][r['degree']]=r
        for key,rows in pairs.items():
            a,b=rows['0'],rows['1']
            role=cfg['roles'][b['word']]
            assert role not in records[key]
            delta=lambda r:float(r['base_nll'])-float(r['more_nll'])
            records[key][role]=dict(category={'er':'err','more':'correct','other':'other','base':'base'}[b['category']],
                switch=delta(b)-delta(a),legal=float(b['er_nll'])-float(b['more_nll']),
                pair=int(a['category']=='base' and b['category']=='more'))
cross=read('phase3/results/crossed_cells.csv')
rows=[]
for trial,n in [('noun',192),('adj16',384),('adj4',384)]:
    sample={k:r for k,r in records.items() if k[0]==trial}
    assert len(sample)==n and all(set(r)==set('PX') for r in sample.values())
    for seed in ['all']+sorted({k[1] for k in sample}):
        sub=[r for k,r in sample.items() if seed=='all' or k[1]==seed]
        both=[r for r in sub if all(r[c]['category'] in ('err','correct') for c in 'PX')]
        for role in 'PX':
            counts=Counter(r[role]['category'] for r in sub)
            denom=counts['correct']+counts['err']
            if trial=='noun':
                v=[r for r in cross if r['delay']=='256' and r['role']==role and (seed=='all' or r['seed']==seed)]
                shift,margin=avg(v,'switch'),avg(v,'legal_over_regular')
                pair=avg([r for r in read('phase3/results/'+('overall' if seed=='all' else 'seed')+'_rates.csv') if r['arm']==role and r['delay']=='256' and (seed=='all' or r['seed']==seed)],'pair')
            else:
                v=[r[role] for r in sub]
                shift,margin,pair=(avg(v,k) for k in ('switch','legal','pair'))
            rows.append(dict(study=trial,seed=seed,arm=role,n=len(sub),correct=counts['correct'],err=counts['err'],fallback=counts['base'],other=counts['other'],denom=denom,
                conditional=counts['err']/denom if denom else None,both_n=len(both),both_err=sum(r[role]['category']=='err' for r in both),
                switch=shift,legal_over_error=margin,pair=pair))
            if seed=='all':print(rows[-1])
save('conditional',rows)
nat=Counter();control=Counter()
with (src/'study2/data/background.jsonl').open(encoding='utf8') as f:
    for line in f:
        _,t,q=json.loads(line)
        c=control if q else nat
        for hit in re.finditer(r'\b[a-z]+ful(?:ler|er)?\b',t.lower()):
            w=hit.group()
            c['raw',w]+=1
            if t.lower()[:hit.start()].endswith('more '):c['more',w]+=1
for c in [nat,control]:
    print('raw, types, more, suffix-er:',sum(v for (k,w),v in c.items() if k=='raw' and w.endswith('ful')),len({w for k,w in c if w.endswith('ful')}),sum(v for (k,w),v in c.items() if k=='more'),[(w,v) for (k,w),v in c.items() if not w.endswith('ful')])
save('ful_inventory',[dict(source=kind,form=w,count=c['raw',w],more_before=c['more',w]) for kind,c in [('natural',nat),('controlled',control)] for w in sorted({w for k,w in c})])
# Paired item by seed differences. Equal weights, resample seed rows and word columns independently.
rng=np.random.default_rng(94533)
res=[]
for study,file,delay in [('noun','phase3/results/pairs',256),('adj16','study2/results/paired',128),('verb','study3/results/contrasts',128)]:
    sub=[r for r in read(file+'.csv') if r['delay']==str(delay) and r['probe']=='AB' and r.get('cue','neutral')=='neutral' and r.get('group','target')=='target']
    seeds=sorted({r['seed'] for r in sub});words=sorted({r['word'] for r in sub})
    by={(r['seed'],r['word']):r for r in sub}
    assert len(by)==len(sub)==len(words)*len(seeds) and len(seeds)==3
    i=rng.integers(0,len(seeds),(50000,len(seeds),1))
    j=rng.integers(0,len(words),(50000,1,len(words)))
    for effect in ['PB','PE','EB','PX']:
        metric=effect+('_S' if study!='noun' else '')
        x=np.array([[float(by[s,w][metric]) for w in words] for s in seeds])
        lo,hi=np.quantile(x[i,j].mean(axis=(1,2)),[.025,.975])
        v=x.mean(axis=1)
        lso=(v.sum()-v)/(len(seeds)-1)
        res.append(dict(study=study,effect=effect,estimate=x.mean(),seed_min=v.min(),seed_max=v.max(),leave_seed_min=lso.min(),leave_seed_max=lso.max(),resample025=lo,resample975=hi))
        print(study,effect,np.round([x.mean(),lo,hi,*v],3))
save('sensitivity',res)

