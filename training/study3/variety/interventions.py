"""Conditional runner. Only a passing pooled delayed endpoint can start branches."""
from mixed import *
import intervene as iv
import analysis as an
import audit as au
from statistics import mean
def permitted():
    verify_config()
    d=read(DEST/'decision.json')
    assert d['plan']==sha(DEST/'PLAN.md') and d['gates']==sha(DEST/'gates.csv')
    v=d['criterion']
    assert v['batch']=='all' and v['delay']==128
    ok=v['dev']>=.4 and v['held']>=.4 and v['target']>=.15 and v['items']>=4 and min(v['control_D'],v['control_M'],v['solo'])>=.75
    assert ok==v['passed']==d['proceed']
    return ok
def prepare():
    iv.F=au.F=T+H
    net.DATA=DATASET
    an.DATA=assess.DATA=DEST/'test'
def train_all():
    bg=net.background()
    net.DATA=DEST/'test'
    for s in RUNS:
        data=[]
        for i,(n,rs) in enumerate(net.schedule(bg,s+35000)[:384],1):
            if i%8==0 and i<=256:n=max(n,32)
            data.append((n,net.batch(rs,n)))
        for rep in REPS:
            iv.ROOT=DEST/rep
            p=iv.ROOT/'base'/str(s)
            state=torch.load(p/'delayed.pt',weights_only=True,map_location='cpu')
            opt,scaler=torch.load(p/'optimizer.pt',weights_only=True,map_location='cpu')
            for v,swap in itertools.product(range(4),[False,True]):
                iv.train(s,v,swap,(state,opt,scaler),data,True)
            del state,opt,scaler
        del data
def report():
    out=DEST/'intervention_results'
    out.mkdir(exist_ok=True)
    rows=[];ctrl=[];ef=[]
    for rep in REPS:
        au.ROOT=DEST/rep
        for batch,seeds in [('first',RUNS[:3]),('second',RUNS[3:])]:
            au.SEEDS=an.SEEDS=seeds
            assess.OUT=out/f'{rep}_{batch}'
            assess.OUT.mkdir(exist_ok=True)
            # audit.audit checks original source integrity. verify_config above checks actual derivative.
            an.compare()
            cells,controls,err=an.collect(seeds)
            ctrl.extend(dict(rep=rep,**r) for r in controls)
            for x in cells:
                if x['probe']!='AB':continue
                if x['mode']=='local' and x['arm']!='X':x['arm']+='X'
                rows.append(dict(rep=rep,**x))
            for row in table(assess.OUT/'contrasts.csv'):
                if row['probe']!='AB':continue
                ef.append(dict(rep=rep,seed=int(row['seed']),delay=int(row['delay']),word=row['word'],
                          **{k:float(v) for k,v in row.items() if k not in ('probe','seed','delay','word')}))
    assert len(rows)==12*2*8*8 and len(ef)==12*2*8
    save(out/'cells.csv',rows)
    save(out/'contrasts.csv',ef)
    for label,fields in [('overall',[]),('seed',['seed']),('word',['word'])]:
        rates=agg(rows,['delay','arm']+fields,list(rows[0])[8:])
        effects=agg(ef,['delay']+fields,list(ef[0])[4:])
        save(out/(label+'_rates.csv'),rates)
        save(out/(label+'_effects.csv'),[dict(**v,**an.flags(v)) for v in effects])
    save(out/'controls.csv',agg(ctrl,['group','delay','mode'],list(ctrl[0])[7:]))
if __name__=='__main__':
    if not permitted():
        print('Delayed pooled criterion failed. No intervention.')
    else:
        validate(True)
        prepare()
        if '--report' not in sys.argv:train_all()
        report()
