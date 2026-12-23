"""Paired probabilities are kept at the individual prompt level until both-form checks."""
from audit import *
from baseline import er,table
import math,statistics as st

def score(a,b):
    assert a['prefix']==b['prefix'] and a['word']==b['word'] and a['test']==b['test']
    e,m=[math.exp(-float(b[k+'_nll'])) for k in ('er','more')]
    assert e+m<=1.0005
    y=b['category']
    return dict(prob_er=e,prob_more=m,mass=e+m,smaller=min(e,m),
        both05=int(min(e,m)>=.05),both10=int(min(e,m)>=.1),both20=int(min(e,m)>=.2),
        er=int(y=='er'),more=int(y=='more'),fallback=int(y=='base'),other=int(y=='other'),
        double=int(b['response']=='more '+er(b['word'])),base=int(a['category']=='base'),
        pair=int(a['category']=='base' and y=='more'),S=float(b['er_nll']),
        more_cost=float(b['more_nll']),base_cost=float(a['base_nll']))
def main():
    audit()
    obs=[]
    for seed in SEEDS:
        for v in range(4):
            p=HERE/'runs'/f'{seed}_{v}'
            cfg=read(p/'done.json')
            for d in [0,128]:
                data=checked(p/f'test{d}.csv')
                for label,rs in group(data,['group','word']):
                    w=label['word']
                    arm=cfg['roles'].get(w,label['group'])
                    sg,cmp=[[r for r in rs if r['degree']==n] for n in ('0','1')]
                    assert len(sg)==(16 if w in FOCUS else 2)
                    for a,b in zip(sg,cmp,strict=True):
                        metrics=score(a,b)
                        obs.append(dict(seed=seed,v=v,delay=d,**label,arm=arm,probe=a['test'],prefix=a['prefix'],
                            response=b['response'],base_response=a['response'],**metrics))
    save('prompts',obs)
    met=list(metrics)
    main=[]
    for label,rs in group(obs,['group','delay','seed','word','probe','prefix']):
        assert len(rs)==4
        def add(arm,items):
            main.append(dict(**label,arm=arm,**{k:st.mean(r[k] for r in items) for k in met}))
        roles={r['arm']:r for r in rs}
        if label['group']=='dual':
            for arm in ARMS:add(arm,[roles[arm]])
            # Make thresholds per model and prompt BEFORE averaging two orderings.
            add('Mix',[roles['MixA'],roles['MixB']])
        elif label['group']=='target':
            for arm in ('P','E'):add(arm,[roles[arm]])
            add('B',[roles['B1'],roles['B2']])
        else:add(rs[0]['arm'],rs)
    for name,unit in [('overall',[]),('seeds',['seed']),('items',['word']),('probe',['probe']),('cells',['seed','word'])]:
        keys=['group','delay']+unit
        tab=means(main,keys+['arm'],met)
        save(name,tab)
        contrasts=[]
        for label,rs in group([r for r in tab if r['group'] in ('target','dual')],keys):
            arms={r['arm']:r for r in rs}
            ds={}
            if label['group']=='dual':
                x=arms['Mix'];m=arms['M16'];e=arms['R16']
                ds=dict(er_gain=x['prob_er']-m['prob_er'],more_gain=x['prob_more']-e['prob_more'],
                    vs_M=x['both10']-m['both10'],vs_R=x['both10']-e['both10'],both10=x['both10'],
                    last_er_gap=arms['MixA']['prob_er']-arms['MixB']['prob_er'])
                ds['direction']=min(ds[k] for k in ['er_gain','more_gain','vs_M','vs_R'])>0
                ds['majority']=x['both10']>.5
            else:
                x,b,e=[arms[k] for k in ('P','B','E')]
                ds=dict(PB=x['S']-b['S'],PE=x['S']-e['S'],EB=e['S']-b['S'],
                    er_PB=x['er']-b['er'],er_PE=x['er']-e['er'],base_PB=x['base']-b['base'])
                ds['direction']=ds['PB']>0 and ds['PE']>0 and max(ds['er_PB'],ds['er_PE'])<0
            contrasts.append(dict(**label,**ds))
        for g in ('target','dual'):
            save(name+'_'+g+'_contrasts',[r for r in contrasts if r['group']==g])
        if not unit:
            for r in tab:
                if r['group'] in ('target','dual'):
                    print(r['delay'],r['arm'],*(round(r[k],4) for k in ['prob_er','prob_more','both10','er','more','base','double','S']))
    # Same word/seed/prefix in each order, so one-sided preferences cannot masquerade as co-availability.
    robust=[]
    for label,rs in group([r for r in obs if r['arm'].startswith('Mix')],['delay','seed','word','prefix']):
        assert len(rs)==2
        robust.append(dict(**label,**{k:min(r[k] for r in rs) for k in ['both05','both10','both20']},
               flip=int(set(r['response'] for r in rs)=={er(label['word']),'more '+label['word']})))
    save('paired_orders',robust)
    save('order_summary',means(robust,['delay'],['both05','both10','both20','flip']))
if __name__=='__main__':main()
