"""Paired early-minus-late comparisons on the same seed, word and probe."""
from pathlib import Path
import csv,statistics as st,json,collections,itertools
P=Path(__file__).resolve().parent
def load(name):
    with (P/f'{name}.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rs):
    with (P/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rs[0]));wr.writeheader();wr.writerows(rs)
def groups(rows,keys):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    for tag,sub in sorted(d.items()):yield dict(zip(keys,tag)),sub
def avg(rs,keys,metrics):
    return [dict(**label,**{k:st.mean(float(r[k]) for r in sub) for k in metrics}) for label,sub in groups(rs,keys)]
def paired(rs,fields,keys,detail=False):
    out=[]
    for label,sub in groups(rs,fields):
        assert len(sub)==2 and {r['rep'] for r in sub}=={'A','B'}
        both={r['position']:r for r in sub}
        a,b=both['early'],both['late']
        delta={k:float(a[k])-float(b[k]) for k in keys}
        if detail:
            v1,v0=float(a['p_V']),float(b['p_V'])
            c1,c0=float(a['p_finish']),float(b['p_finish'])
            delta['selection_component']=(v1-v0)*(c1+c0)/2
            delta['completion_component']=(c1-c0)*(v1+v0)/2
            delta['probability_change']=v1*c1-v0*c0
            assert abs(sum(delta[k] for k in ['selection_component','completion_component'])-delta['probability_change'])<1e-10
            delta['direct']=int(a['outcome']=='direct')-int(b['outcome']=='direct')
        out.append(dict(**label,**delta))
    return out
def main():
    cells=load('cells');examples=load('examples')
    keys=list(cells[0])[7:]
    assert keys[0]=='direct'
    pairfields=['batch','seed','delay','group','word']
    diff=paired(cells,pairfields,keys)
    assert len(diff)==192
    write('paired',diff)
    obs=paired(examples,pairfields+['test','id'],['p_V','top_V','p_finish','first_cost','finish_cost','p_stop','along'],True)
    dk=list(obs[0])[7:]
    stats=[]
    for batch in ['first','second','all']:
        subset=lambda rs:[r for r in rs if batch=='all' or r['batch']==batch]
        for label,sub in groups(subset(cells),['delay','group']):
            by={r['position']:r for r in avg(sub,['position'],keys)}
            n=len(sub)*8
            for pos in ['late','early','delta']:
                vals={k:by[pos][k] if pos in by else by['early'][k]-by['late'][k] for k in keys}
                stats.append(dict(batch=batch,**label,position=pos,n=n,**vals))
    write('summary',stats)
    for f,unit in [('seed','seed'),('word','word')]:
        write(f+'_values',avg(cells,['delay','group',unit,'position'],keys))
        write(f+'_delta',avg(diff,['delay','group',unit],keys))
    write('decomposition',avg(obs,['delay','group'],dk))
    write('probe_deltas',avg(obs,['delay','group','test'],dk))
    write('seed_decomposition',avg(obs,['delay','group','seed'],dk))
    stab=[]
    for f in ['seed','word']:
        for label,sub in groups([r for r in load(f+'_delta') if r['delay']=='128'],['group']):
            for k in ['top_V','p_V','p_finish','p_direct','direct','along','S','first_cost','finish_cost','open_direct']:
                vals=[float(r[k]) for r in sub]
                loo=[st.mean(vals[:i]+vals[i+1:]) for i in range(len(vals))]
                stab.append(dict(**label,unit=f,metric=k,up=sum(v>0 for v in vals),down=sum(v<0 for v in vals),tied=vals.count(0),
                    low=min(vals),high=max(vals),leave_one_out_min=min(loo),leave_one_out_max=max(loo)))
    write('stability',stab)
    for r in stats:
        if r['delay']=='128' and r['batch']=='all':
            print(r['group'],r['position'],*[round(r[k]*100,2) for k in ['p_V','top_V','p_finish','direct','make','along','end','p_direct']])
    checks=[]
    for r in load('decomposition'):
        ref=next(x for x in stats if x['batch']=='all' and x['group']==r['group'] and x['delay']==r['delay'] and x['position']=='delta')
        assert abs(float(r['probability_change'])-ref['p_direct'])<1e-6
        assert abs(float(r['direct'])-ref['direct'])<1e-6
        checks.append(abs(ref['S']-ref['first_cost']-ref['finish_cost']))
    assert max(checks)<1e-6
    print('Max decomposition residual',max(checks))
if __name__=='__main__':main()
