"""Aggregate within item and within seed. X only differs locally from P."""
from audit import *
def measures(rows):
    sg,pl=[[r for r in rows if r['num']==n] for n in ('SG','PL')]
    assert len(sg)==len(pl)>0
    for a,b in zip(sg,pl):
        assert a['test']==b['test'] and a['word']==b['word']
        if a['explicit']=='False':assert a['prefix']==b['prefix']
        else:assert a['prefix'].endswith('one ') and b['prefix'].endswith('two ')
    def avg(rs,key):return st.mean(float(r[key]) for r in rs)
    irregular=sg[0]['group']=='irregular'
    return dict(S=avg(pl,'reg_nll'),SGcost=avg(sg,'gold_nll'),PLcost=avg(pl,'gold_nll'),
        SG=avg(sg,'correct'),PL=avg(pl,'correct'),
        pair=st.mean(int(a['correct'])*int(b['correct']) for a,b in zip(sg,pl)),
        falsePL=st.mean(a['greedy']==b['expected'] for a,b in zip(sg,pl)),
        same=st.mean(a['greedy']==b['greedy'] for a,b in zip(sg,pl)),
        regular=avg(pl,'regular_hit') if irregular else 0.,
        retreat=st.mean(r['greedy']==r['word'] for r in pl),
        other=st.mean(r['greedy']!=r['word'] and r['correct']=='0' and
            (not irregular or r['regular_hit']=='0') for r in pl))
def subsets(rs,target=True):
    for explicit in ('False','True'):
        for sub in (['AB','A','B','C'] if target else ['AB']):
            rows=[r for r in rs if r['explicit']==explicit and r['test'] in sub]
            if rows:yield dict(cue='explicit' if explicit=='True' else 'neutral',probe=sub),rows
def collect(seeds):
    cells=[];controls=[];origins=[]
    for seed in seeds:
        for group,rs in groups(readrows(PRE/'base'/f'M_{seed}',0),'group'):
            for meta,sub in subsets(rs,False):
                origins.append(dict(seed=seed,**group,**meta,**measures(sub)))
        for v in range(4):
            for mode in MODES:
                p=folder(seed,v,mode)
                info=get(p/'done.json')
                assert list(info['roles'].values())==[(['P' if mode=='aligned' else 'X','E','B1','B2'])[(i+v)%4] for i in range(4)]
                for delay in DELAYS:
                    meta=dict(delay=delay,seed=seed,v=v,mode=mode)
                    for group,rs in groups(readrows(p,delay),'group'):
                        if group['group']!='irregular':
                            for label,sub in subsets(rs,False):
                                controls.append(dict(**meta,**group,**label,**measures(sub)))
                            continue
                        for w in PL:
                            for label,sub in subsets([r for r in rs if r['word']==w]):
                                assert len(sub)=={'AB':32,'A':16,'B':16,'C':4}[label['probe']]
                                cells.append(dict(**meta,word=w,role=info['roles'][w],**label,**measures(sub)))
    return cells,controls,origins
def contrasts(cells):
    met=list(cells[0])[8:]
    assert met[0]=='S'
    comp=[];long=[]
    for label,rs in groups(cells,'delay','cue','probe','seed','word'):
        assert len(rs)==8
        roles={}
        for mode,focus,base,extra in [('aligned','P','B','E'),('local','X','BX','EX')]:
            arms={r['role']:r for r in rs if r['mode']==mode}
            assert set(arms)=={focus,'B1','B2','E'}
            roles[focus]=arms[focus]
            roles[extra]=arms['E']
            roles[base]={k:.5*(arms['B1'][k]+arms['B2'][k]) for k in met}
        p,b,e,x,bx,ex=[roles[k] for k in ['P','B','E','X','BX','EX']]
        assert p['v']==x['v']
        for k,val in roles.items():
            assert abs(sum(val[m] for m in ['PL','regular','retreat','other'])-1)<1e-7
            long.append(dict(**label,arm=k,**{m:val[m] for m in met}))
        row=dict(**label,PB=p['S']-b['S'],PE=p['S']-e['S'],EB=e['S']-b['S'],
            PX=p['S']-x['S'],XB=x['S']-bx['S'],adjusted=(p['S']-b['S'])-(x['S']-bx['S']),
            SG_diff=p['SG']-b['SG'],SGcost_diff=p['SGcost']-b['SGcost'],
            reg_PB=p['regular']-b['regular'],reg_PE=p['regular']-e['regular'],
            reg_PX=p['regular']-x['regular'],PL_PX=p['PL']-x['PL'],pair_PX=p['pair']-x['pair'],
            PLcost_PX=p['PLcost']-x['PLcost'],pair_P=p['pair'])
        comp.append(row)
    return long,comp,met
def criteria(r):
    return dict(suppression=r['PB']>0 and r['PE']>0 and r['reg_PB']<0 and r['reg_PE']<0,
        semantic=r['PX']>0 and r['reg_PX']<0 and r['PL_PX']>0 and r['pair_PX']>0,
        preservation=r['SG_diff']>=-.05 and r['SGcost_diff']<=.20,
        pair_majority=r['pair_P']>.5)
def main(partial):
    seeds=[s for s in SEEDS if all((folder(s,v,m)/'done.json').exists() for v in range(4) for m in MODES)]
    if not seeds:return
    if not partial:assert seeds==SEEDS
    check(partial)
    cells,controls,origins=collect(seeds)
    arms,comp,met=contrasts(cells)
    metrics=list(comp[0])[5:]
    primary=lambda data:[r for r in data if r['probe']=='AB' and r['cue']=='neutral']
    def save(name,rs):
        if not partial:write(name,rs)
    save('cells',cells);save('pairs',comp);save('arm_cells',arms);save('origins',origins)
    save('controls',aggregate(controls,['mode','cue','delay','group'],['SG','PL','pair']))
    save('strata',aggregate(arms,['cue','probe','delay','arm'],met))
    save('strata_effects',aggregate(comp,['cue','probe','delay'],metrics))
    for unit,name in [([], 'overall'),(['seed'],'seed'),(['word'],'word')]:
        rows=aggregate(primary(comp),['delay']+unit,metrics)
        levels=aggregate(primary(arms),['delay']+unit+['arm'],met)
        save(name+'_effects',[dict(**r,**criteria(r)) for r in rows])
        save(name+'_rates',levels)
        if not unit:
            print('seeds',seeds)
            for r in rows:print(r['delay'],*(round(r[k],4) for k in metrics),criteria(r))
            for r in levels:
                if r['arm'] in ['P','X','E','B']:print(r['delay'],r['arm'],*(round(r[k],3) for k in met))
    # Leave one word out for robustness, no change to the full analysis.
    leave=[]
    for w in PL:
        for r in aggregate([r for r in primary(comp) if r['word']!=w],['delay'],metrics):
            leave.append(dict(omitted=w,**r,**criteria(r)))
    save('sensitivity',leave)
if __name__=='__main__':
    import sys
    main('--partial' in sys.argv)
