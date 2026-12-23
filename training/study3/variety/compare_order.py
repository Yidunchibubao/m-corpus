"""Compute contrasts on matched item and seed, not independent sentence trials."""
from pathlib import Path
import csv,json,statistics as st,math,collections
P=Path(__file__).resolve().parent
BASE=P.parent/'choice'
def load(f,path=P):
    with (path/(f+'.csv')).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def write(f,rs):
    with (P/(f+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(rs[0]));wr.writeheader();wr.writerows(rs)
def groups(rows,keys):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    for tag,rs in sorted(d.items()):yield dict(zip(keys,tag)),rs
def averages(data,fields,keys):
    return [dict(**label,**{k:st.mean(float(x[k]) for x in rows) for k in keys}) for label,rows in groups(data,fields)]
def collect(name,keys,extra=()):
    old=load(name,BASE);new=load(name)
    assert len(old)==len(new)
    both=[];effects=[]
    for lab,rows in groups(old+new,['batch','seed','delay','group','word',*extra]):
        assert len(rows)==4
        by={pos:[r for r in rows if r['position']==pos] for pos in ['early','late','mixed']}
        assert [len(by[k]) for k in by]==[1,1,2]
        assert sorted(r['rep'] for r in by['mixed'])==['A','B']
        assert by['early'][0]['rep']!=by['late'][0]['rep']
        by['single']=by['early']+by['late']
        def value(r,key):
            if key=='direct' and name=='examples':return int(r['outcome']=='direct')
            if key=='p_direct' and name=='examples':return math.exp(-float(r['direct_score']))
            return float(r[key])
        mean={pos:{k:st.mean(value(r,k) for r in rs) for k in keys} for pos,rs in by.items()}
        for pos,v in mean.items():both.append(dict(**lab,condition=pos,**v))
        for ref in ('single','early','late'):
            out=dict(**lab,reference=ref,**{k:mean['mixed'][k]-mean[ref][k] for k in keys})
            if name=='examples':
                # Average the symmetric two-factor decomposition over both assignments.
                terms=[]
                for a in by['mixed']:
                    for b in by[ref]:
                        if ref=='single' and a['rep']!=b['rep']:continue
                        v,w=[float(j['p_V']) for j in (a,b)]
                        x,y=[float(j['p_finish']) for j in (a,b)]
                        terms.append(((v-w)*(x+y)*.5,(x-y)*(v+w)*.5))
                assert len(terms)==2
                out['selection_component'],out['completion_component']=map(st.mean,zip(*terms))
                assert abs(out['p_direct']-out['selection_component']-out['completion_component'])<1e-6
            effects.append(out)
    return both,effects
def run():
    keys=list(load('cells')[0])[7:]
    assert keys[0]=='direct'
    both,diff=collect('cells',keys)
    write('matched_cells',both);write('contrasts',diff)
    for lab,fields in [('seed',['seed']),('word',['word']),('overall',[]),('batch',['batch'])]:
        write(lab+'_rates',averages(both,['delay','group','condition']+fields,keys))
        write(lab+'_deltas',averages(diff,['delay','group','reference']+fields,keys))
    examples=['p_V','raw_V','p_finish','p_stop','p_direct','top_finish','direct']
    _,dx=collect('examples',examples,['test','id'])
    columns=examples+['selection_component','completion_component']
    for name,fields in [('decomposition',[]),('by_probe',['test']),('decomposition_seed',['seed'])]:
        write(name,averages(dx,['delay','group','reference']+fields,columns))
    refs=load('overall_deltas')
    for r in load('decomposition'):
        t=next(x for x in refs if all(x[k]==r[k] for k in ['delay','group','reference']))
        assert all(abs(float(r[k])-float(t[k]))<1e-6 for k in examples)
    stability=[]
    for unit in ['word','seed']:
        rows=[r for r in load(unit+'_deltas') if r['delay']=='128']
        for meta,sub in groups(rows,['group','reference']):
            for k in ['direct','p_direct','p_V','p_finish','raw_V','S','solo','open_direct']:
                vals=[float(x[k]) for x in sub]
                loo=[st.mean(vals[:i]+vals[i+1:]) for i in range(len(vals))]
                stability.append(dict(**meta,unit=unit,key=k,positive=sum(v>1e-10 for v in vals),
                    negative=sum(v< -1e-10 for v in vals),low=min(vals),high=max(vals),loo_low=min(loo),loo_high=max(loo)))
    write('stability',stability)
    for r in load('overall_rates'):
        if r['delay']=='128':
            print(r['group'],r['condition'],*[round(float(r[k])*100,2) for k in ['p_V','raw_V','p_finish','direct','make','end','p_direct']])
if __name__=='__main__':run()
