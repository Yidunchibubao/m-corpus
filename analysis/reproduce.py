"""Offline reanalysis from scored cells. Run with Python 3.11+ from any directory."""
from pathlib import Path
import hashlib,sys,runpy,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'; R=ROOT/'results'; R.mkdir(exist_ok=True)
def load(name):
    return pd.read_csv(D/(name+'.csv'),float_precision='round_trip')
def save(frame,key):
    frame.to_csv(R/(key+'.csv'),index=False,float_format='%.14g')
def same(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-8,rtol=0)
def check():
    if not __debug__:raise RuntimeError('Run without -O')
    for line in (ROOT/'inputs.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
    for row in load('sources').itertuples():
        assert len(load(row.dataset))==row.rows
    print('Input checksums and row counts verified.')
def effects():
    paired=[];rates=[]
    for study,err,legal,base in [('noun','regular','PL','SG'),('adj16','er','more','base'),('adj4','er','more','base'),('verb','direct','make','solo')]:
        d=load(study)
        if study.startswith('adj'):d=d[d.group=='target']
        if study=='verb':d=d[(d['mode']=='aligned') | (d.arm=='X')]
        z=d.pivot(index=['seed','word'],columns='arm',values='S')
        assert len(z)==(12 if study=='noun' else 24) and z.notna().all().all()
        v=pd.DataFrame({k:z[k[0]]-z[k[1]] for k in ['PB','PE','EB','PX']})
        same(v.PB-v.EB,v.PE)
        paired.append(v.reset_index().assign(study=study))
        for arm,f in d.groupby('arm'):
            rates.append(dict(study=study,arm=arm,n_cells=len(f),S=f.S.mean(),error=f[err].mean(),alternative=f[legal].mean(),base=f[base].mean(),pair=f.pair.mean()))
    p=pd.concat(paired,ignore_index=True);save(p,'paired')
    q=p.groupby('study')[['PB','PE','EB','PX']].mean()
    assert np.array_equal(q.loc[['noun','adj16','verb'],'PB'].round(2).values,[3.19,11.28,3.79])
    save(q.reset_index(),'effects');save(pd.DataFrame(rates),'rates')
    print(q.round(3).to_string())
    print('All four contrast families are paired within seed and word.')
def checks():
    n=load('noun_match')
    tab=pd.crosstab(n.P,n.X)
    assert len(n)==192 and tab.loc['regularized','singular']==26
    same(tab.loc[['plural','regularized'],['plural','regularized']],[[14,0],[0,16]])
    save(tab.reset_index(),'noun_transitions')
    eligible=n[['P','X']].isin(['plural','regularized'])
    counts=[]
    aux=load('conditional')
    for arm in ['P','X']:
        observed=aux.query("study=='noun' and seed=='all' and arm==@arm").iloc[0]
        count=int(eligible[arm].sum())
        errors=int(n[arm].eq('regularized').sum())
        both=n[eligible.all(axis=1)][arm]
        wrong=int(both.eq('regularized').sum())
        same([count,errors,len(both),wrong],[observed.denom,observed.err,observed.both_n,observed.both_err])
        counts.append(dict(arm=arm,n=len(n),eligible=count,errors=errors,conditional=errors/count,
                           shared=len(both),shared_errors=wrong,shared_conditional=wrong/len(both)))
    save(pd.DataFrame(counts),'noun_selection')
    histories=[]
    for name,cost,base,err,correct in [('noun','SGcost','SG','regular','PL'),
             ('adj16','base_cost','base','er','more'),('adj4','base_cost','base','er','more'),
             ('verb','solo_cost','solo','direct','make')]:
        frame=load(name)
        if name.startswith('adj'):frame=frame.query("group=='target'")
        if name=='verb':frame=frame[(frame['mode']=='aligned') | (frame.arm=='X')]
        v=frame.groupby('arm')[[cost,base,err,correct,'pair','S']].mean()
        shift=v.loc['P']-v.loc['X']
        gap=v.loc['P']-v.loc['B']
        histories.append(dict(study=name,cost_vs_B=gap[cost],accuracy_vs_B=gap[base],
                         retention=gap[cost]<=.20 and gap[base]>=-.05,
                         S_vs_X=shift.S,error_vs_X=shift[err],correct_vs_X=shift[correct],
                         pair_vs_X=shift['pair'],joint_semantic=shift.S>0 and shift[err]<0 and
                         shift[correct]>0 and shift['pair']>0))
    audit=pd.DataFrame(histories)
    assert not audit.joint_semantic.any()
    save(audit,'criteria')
    for name,key,vals in [
        ('noun_early','model','PB PE EB regP regB regE'),('noun_dose','dose','P_correct P_sg P_both P_regular PB PE EB'),
        ('noun_order','condition','correct_sg correct_pl pair regular'),('noun_cross','role','switch legal_over_regular'),
        ('adj_char','group','base er more fallback other'),('adj_morph','group','base er more fallback other'),
        ('verb_origin','group','direct make solo'),('swap','delay','er_last_er more_last_er both_orders'),
        ('verb_parts','arm','first_V finish_object'),('noun_parts','contrast','stem suffix boundary total')]:
        frame=load(name)
        if name=='noun_order':frame=frame[frame.dose==32]
        save(frame.groupby(key)[vals.split()].mean().reset_index(),name)
    v=load('variants');v=v[v.arm.isin(['MixA','MixB'])].copy()
    assert len(v)==384
    for frac in [5,10,20]:
        key='both%02d'%frac
        same((v[['prob_er','prob_more']].min(axis=1)>=frac/100).astype(int),v[key])
    assert v.both10.sum()==51
    save(v.groupby('seed')[['both05','both10','both20','er','more','double']].sum().reset_index(),'variants')
    assert load('swap').query('delay==128').both_orders.sum()==24
    z=load('adj16').query("group=='target'").groupby('arm')[['stem','suffix','S']].mean()
    same(z.stem+z.suffix,z.S)
    save(z.reset_index(),'adj_parts')
    for name in ['adj16','adj4']:
        save(load(name).groupby(['group','arm'])[['er','more','base','double','fallback','pair','S']].mean().reset_index(),name+'_rates')
def delay():
    trial=load('delay_trials');init=load('delay_immediate');meta=load('delay_dev');cell=load('delay_cells')
    keys=['seed','rep','arm','permutation']
    assert len(meta)==96 and not meta.duplicated(keys).any()
    audit=json.loads((D/'checks.json').read_text())
    assert audit['n']==2*len(trial) and audit['max_abs']==0 and audit['mismatches']==len(load('delay_first_check'))==11
    assert len(trial)==24576 and len(cell)==1536
    assert all(sorted(v)==list(range(128)) for v in json.loads((D/'orders.json').read_text()))
    match=['seed','rep','group','word','id']
    assert not trial.duplicated(match+['arm','permutation']).any()
    a=trial.merge(init[match+['decision']],on=match,validate='many_to_one',how='left')
    assert a.decision.notna().all()
    same(a.direct,(a.outcome=='direct').astype(int))
    same(a.make,(a.outcome=='make').astype(int))
    same(a.p_direct,a.p_V*a.p_finish)
    cols=['direct','make','raw_V','p_V','p_finish','p_direct','wrong_make','end']
    nodes=keys+['group','word']
    same(a.groupby(nodes)[cols].mean().sort_index(),cell.set_index(nodes)[cols].sort_index())
    a['initial']=(a.decision=='direct').astype(int)
    a['kept']=a.initial*a.direct;a['lost']=a.initial-a.kept;a['gained']=a.direct-a.kept
    a['either']=a.direct+a.make
    v=a.groupby(keys+['group'])[cols+['initial','kept','lost','gained','either']].mean().reset_index()
    same(v[v.group=='dev'].set_index(keys).direct.sort_index(),meta.set_index(keys).dev.sort_index())
    per=v.groupby(['seed','rep','arm','group']).mean(numeric_only=True).drop(columns='permutation')
    by=per.groupby(['seed','arm','group']).mean()
    summary=by.groupby(['arm','group']).mean()
    summary['retained']=summary.kept/summary.initial
    same(summary.loc[(slice(None),'dev'),'direct'].values,[291/768,231/768,273/768,280/768])
    save(summary.reset_index(),'delay')
    sv=by.direct.unstack('arm')
    sv['BA']=sv.B-sv.A;sv['DC']=sv.D-sv.C;sv['CA']=sv.C-sv.A;sv['DB']=sv.D-sv.B;sv['interaction']=sv.DC-sv.BA
    save(sv.reset_index(),'delay_seed')
    save(v.groupby(['arm','permutation','group']).direct.mean().reset_index(),'delay_orders')
    save(meta.groupby('arm')[['nll','direct','make']].mean().reset_index(),'controls')
    v['schedule']=np.where(v.arm.isin(['A','B']),'original','quarter')
    spread=v.groupby(['seed','rep','group','schedule']).direct.agg(lambda x:x.max()-x.min())
    save(spread.groupby(['group','schedule']).mean().reset_index(name='range'),'spread')
    rep=load('delay_reproduction')
    assert (rep.changed0+rep.changed128).sum()==0 and (rep.diff0==0).sum()==10
    assert load('delay_match').direct_diff.sum()==0
    assert (summary.xs('dev',level='group').direct<.4).all()
    print('Delay gate failed in every condition, as recorded.')
if __name__=='__main__':
    check();effects();checks();delay()
    if '--quick' not in sys.argv:
        runpy.run_path(str(ROOT/'analysis/bayes.py'),run_name='__main__')
        old=load('posterior_reference')
        new=pd.read_csv(R/'posterior.csv')
        assert len(new)==60 and new[['study','effect']].equals(old[['study','effect']])
        np.testing.assert_allclose(new.iloc[:,2:],old.iloc[:,2:],atol=1.e-6,rtol=0)
        assert new.loc[new.effect.isin(['PB','PE']),'lo'].gt(0).all()
        eb=new.loc[new.effect=='EB']
        assert (eb.lo.lt(0)&eb.hi.gt(0)).all()
        runpy.run_path(str(ROOT/'analysis/figures.py'),run_name='__main__')
        print('Verified all posterior summaries and rebuilt figures.')
