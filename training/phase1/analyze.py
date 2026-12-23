"""Paired within-item comparisons. No probe-wise null hypothesis tests."""
from design import *
import csv, statistics as st, math, collections, argparse
results=ROOT/'results'
results.mkdir(exist_ok=True)
def write(file,rows):
    with (results/file).open('w',encoding='utf-8-sig',newline='') as h:
        out=csv.DictWriter(h,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
def avg(rows,k):
    return st.mean(float(r[k]) for r in rows)
def split(rows,keys):
    bins=collections.defaultdict(list)
    for r in rows:bins[tuple(r[k] for k in keys)].append(r)
    for k,rs in sorted(bins.items()):
        yield dict(zip(keys,k)),rs
def aggregate(records,keys,fields):
    return [dict(**meta,**{k:avg(rows,k) for k in fields}) for meta,rows in split(records,keys)]
def analyze(require_all=True):
    audit=[]; summaries=[]; detail=[]
    expected={f'{m}_{s}_{v}' for m in ['M','ID','Text'] for s in [131,167,211] for v in range(4)}
    folders=sorted((ROOT/'runs').glob('*/done.json'))
    if require_all:assert {f.parent.name for f in folders}==expected
    for f in folders:
        path=f.parent
        info=json.loads(f.read_text())
        assert info['steps']==2495 and info['skipped']==0
        history=json.loads((path/'history.json').read_text())
        assert len(history)==256
        arms=info['arms']
        assert sorted(arms.values())==list('BEPU')
        assert (path/'end.pt').exists()
        base=dict(model=info['mode'],seed=info['seed'],version=info['version'])
        for w in words:
            observed=[r for r in history if r[2]==w]
            s=sum(r[3]=='SG' for r in observed);p=len(observed)-s
            a=arms.get(w,'ctrl')
            assert (s,p)==dict(U=(0,0),B=(32,0),P=(32,16),E=(48,0),ctrl=(32,0))[a]
            assert all(r[4].split()[-1]==(w if r[3]=='SG' else pmap[w])+'.' for r in observed)
            audit.append(dict(**base,word=w,arm=a,sg=s,pl=p,seconds=info['seconds']))
        for step in (1248,2495):
            with (path/f'dose{step}.csv').open() as stream:allrows=list(csv.DictReader(stream))
            assert len(allrows)==896
            for r in allrows:
                assert math.isfinite(float(r['reg_nll'])) and math.isfinite(float(r['gold_nll']))
                if r['group']=='irregular' and r['explicit']=='False' and r['test']!='C' and step==2495:
                    detail.append(dict(**base,arm=arms[r['word']],**{k:r[k] for k in ['word','num','test','prefix','expected','greedy','regular_hit','reg_nll','gold_nll']}))
            for meta,rs in split(allrows,['word','group','explicit']):
                w=meta['word']
                for t in (['AB','A','B','C'] if w in words else ['A']):
                    sub=[r for r in rs if r['test'] in t]
                    sg=[r for r in sub if r['num']=='SG'];pl=[r for r in sub if r['num']=='PL']
                    assert len(sg)==len(pl)>0
                    assert all(a['prefix']==b['prefix'] for a,b in zip(sg,pl)) if meta['explicit']=='False' else True
                    summaries.append(dict(**base,step=step,**meta,test=t,arm=arms.get(w,'ctrl' if w in words else 'seen'),
                          S=avg(pl,'reg_nll'),legal=avg(pl,'gold_nll'),sg_nll=avg(sg,'gold_nll'),
                          sg_acc=avg(sg,'correct'),regularized=avg(pl,'regular_hit'),legal_acc=avg(pl,'correct'),
                          paired_acc=st.mean(int(a['correct'])*int(b['correct']) for a,b in zip(sg,pl))))
    if not audit:return
    write('exposure_audit.csv',audit);write('predictions.csv',detail)
    write('scores.csv',summaries)
    # Primary unit is a seed x lemma, paired across four rotations.
    pairs=[]
    for meta,rs in split([r for r in summaries if r['group']=='irregular'],['model','step','test','explicit','seed','word']):
        if len(rs)!=4:continue
        v={r['arm']:r for r in rs}
        assert len(v)==4
        u,b,p,e=[v[k]['S'] for k in 'UBPE']
        pairs.append(dict(**meta,U=u,B=b,P=p,E=e,PE=p-e,PB=p-b,EB=e-b,PU=p-u,EU=e-u,
                   legalPB=v['P']['legal']-v['B']['legal'],sgPB=v['P']['sg_nll']-v['B']['sg_nll'],
                   regP=v['P']['regularized'],regB=v['B']['regularized'],regE=v['E']['regularized']))
    print(len(folders),'runs,',len(pairs),'paired cells')
    if not pairs:return
    keys=['U','B','P','E','PE','PB','EB','PU','EU','legalPB','sgPB','regP','regB','regE']
    primary=[r for r in pairs if r['test']=='AB' and r['explicit']=='False' and r['step']==2495]
    write('paired.csv',pairs)
    for k in ['seed','word']:
        write('by_'+k+'.csv',aggregate(primary,['model',k],keys))
    write('strata.csv',aggregate(pairs,['model','step','test','explicit'],keys))
    write('primary.csv',aggregate(primary,['model'],keys))
    sens=[]
    for meta,rs in split(primary,['seed','word']):
        d={r['model']:r for r in rs}
        if 'M' in d and 'ID' in d:
            sens.append(dict(**meta,**{k:d['M'][k]-d['ID'][k] for k in ['PE','PB','EB']}))
    if sens:write('semantic.csv',sens)
    fields=['S','legal','sg_nll','sg_acc','regularized','legal_acc','paired_acc']
    write('checks.csv',aggregate([r for r in summaries if r['step']==2495 and r['explicit']=='False' and
               (r['test']=='AB' or (r['test']=='A' and r['arm']=='seen'))],['model','arm'],fields))
    print((results/'primary.csv').read_text(encoding='utf-8-sig'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    analyze(not parser.parse_args().partial)
