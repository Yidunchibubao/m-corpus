"""Separate endpoint comparisons from within-training descriptive curves."""
from pathlib import Path
import csv,json,statistics,collections
def save(name,rows):
    with open('results/'+name+'.csv','w',newline='',encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)

def summarize(rows):
    sg=[r for r in rows if r['num']=='SG']
    pl=[r for r in rows if r['num']=='PL']
    assert len(pl)==len(sg) and all(a['word']==b['word'] for a,b in zip(sg,pl))
    def avg(items):
        return round(statistics.mean(map(float,items)),5)
    return dict(n_pairs=len(sg),singular=avg(r['correct'] for r in sg),
            plural_reference=avg(r['correct'] for r in pl),
            regularized=avg(r['regular_hit'] for r in pl),
            both_reference=avg(int(a['correct'])*int(b['correct']) for a,b in zip(sg,pl)),
            reg_NLL_PL=avg(r['reg_nll'] for r in pl),
            standard_NLL_SG=avg(r['gold_nll'] for r in sg))
def collect():
    Path('results').mkdir(exist_ok=True)
    groups=[]; perword=[]; details=[];runs=[]
    for info in sorted(Path('runs').glob('s*_e1_b*/run.json')):
        cfg=json.loads(info.read_text());cap=cfg['dose']
        assert len(set(i for i,k in cfg['schedule']))==cap and not cfg['skips']
        runs.append({k:v for k,v in cfg.items() if k!='schedule'})
        for b in ([4,8,16,32,64] if cap==64 else [cap]):
            f=info.parent/f'dose{b}.csv'
            with f.open() as h:rows=list(csv.DictReader(h))
            assert len(rows)==640
            modes=['endpoint'] if b==cap else []
            if cap==64:modes+=['trajectory']
            for mode in modes:
                meta=dict(mode=mode,b=b,seed=cfg['seed'],step=int(rows[0]['step']))
                assert mode!='endpoint' or cfg['steps']==meta['step']
                for e in ['False','True']:
                    for g in ['irregular','control','positive']:
                        for test in (['A'] if g=='positive' else ['A','B','C','ABC']):
                            rs=[r for r in rows if r['explicit']==e and r['group']==g and r['test'] in test]
                            attrs=dict(**meta,explicit=e,test=test,group=g)
                            groups.append(dict(**attrs,**summarize(rs)))
                            if e=='False' and test=='ABC':
                                for w in sorted(set(r['word'] for r in rs)):
                                    perword.append(dict(**attrs,word=w,**summarize([r for r in rs if r['word']==w])))
                            if e=='False' and test!='ABC' and g!='positive':
                                details.extend(dict(**r,mode=mode) for r in rs)
    save('by_group',groups);save('by_word',perword);save('runs',runs);save('neutral_predictions',details)
    summary=[]
    for mode in ['endpoint','trajectory']:
        for b in [4,8,16,32,64]:
            rows=[r for r in groups if r['mode']==mode and r['b']==b and r['explicit']=='False']
            if len(rows)!=18:continue
            def select(g,t='ABC'):
                return sorted([r for r in rows if r['group']==g and r['test']==t],key=lambda x:x['seed'])
            def metric(rs,key):
                assert len(rs)==2 and rs[0]['seed']!=rs[1]['seed']
                return round(statistics.mean(r[key] for r in rs),4)
            c=select('control');i=select('irregular');p=select('positive','A')
            summary.append(dict(mode=mode,b=b,irr_SG=metric(i,'singular'),control_SG=metric(c,'singular'),
                        control_PL=metric(c,'regularized'),irr_regularized=metric(i,'regularized'),
                        irr_reg_NLL=metric(i,'reg_NLL_PL'),control_reg_NLL=metric(c,'reg_NLL_PL'),
                        seen_both=metric(p,'both_reference'),control_PL_seed17=c[0]['regularized'],
                        control_PL_seed41=c[1]['regularized']))
    save('summary',summary)
    print(Path('results/summary.csv').read_text(encoding='utf-8-sig'))
if __name__=='__main__':collect()
