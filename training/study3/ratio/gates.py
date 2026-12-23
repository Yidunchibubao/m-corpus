"""Choose a single background on development-only results before evaluating the test panel."""
from trial import *
from verify_input import check_histories,check_corpora
from assess import group,agg,checked,metrics
import statistics as st
def summarize(folder):
    cells=[]
    for c in RATES:
        root=config(c,folder)
        for seed,d in itertools.product(SEEDS,(0,128)):
            p=root/('base' if folder=='dev' else 'test')/str(seed)
            rs=checked(p,d)
            for fields,sub in group(rs,['group','word']):
                z=metrics(sub)
                assert abs(z['make']+z['direct']+z['other']-1)<1e-6
                cells.append(dict(condition=c,seed=seed,delay=d,**fields,**z))
    assert len(cells)==9*2*(len(DEV+PURE+M) if folder=='dev' else len(F))
    save(HERE/f'{folder}_cells.csv',cells)
    return cells
def selection(cells):
    candidates=[];rows=[]
    for c in RATES:
        delayed=[r for r in cells if r['condition']==c and r['delay']==128]
        def metric(g,k):return st.mean(r[k] for r in delayed if r['group']==g)
        vals=[st.mean(r['direct'] for r in delayed if r['group']=='dev' and r['seed']==s) for s in SEEDS]
        mean=metric('dev','direct')
        direct=metric('direct','direct')
        make=metric('make','make')
        eligible=mean>=.4 and direct>=.75 and make>=.75
        rows.append(dict(condition=c,dev=mean,minimum=min(vals),trained_D=direct,trained_M=make,eligible=eligible,by_seed=vals))
        if eligible:candidates.append((min(vals),mean,RATES[c],c))
    return dict(choices=rows,selected=max(candidates)[-1] if candidates else None,dev_sha=sha(HERE/'dev_cells.csv'))
def unlock():
    assert (HERE/'selection.json').exists()
    obj=net.setup(0)[0]
    for c,s in itertools.product(RATES,SEEDS):
        root=config(c,'test')
        p=root/'test'/str(s)
        p.mkdir(exist_ok=True)
        b=root/'base'/str(s)
        for d,ck in [(0,'immediate.pt'),(128,'origin.pt')]:
            src=torch.load(b/ck,map_location='cpu',weights_only=True)
            obj.load_state_dict(src[0] if d else src)
            net.evaluate(obj,p,d)
def decision(cells,selection):
    met=list(cells[0])[5:]
    assert met[0]=='direct'
    for name,unit in [('means',[]),('words',['word']),('seeds',['seed'])]:
        save(HERE/f'{name}.csv',agg(cells,['condition','delay','group']+unit,met))
    out=[]
    for c,delay,s in itertools.product(RATES,[0,128],SEEDS+['all']):
        sub=[r for r in cells if r['condition']==c and r['delay']==delay and (s=='all' or r['seed']==s)]
        g={r['group']:r for r in agg(sub,['group'],met)}
        n=len({r['word'] for r in sub if r['group']=='target' and r['direct']>0})
        z=dict(dev=g['dev']['direct'],held=g['held']['direct'],target=g['target']['direct'],items=n,
               solo=g['target']['solo'],trained_direct=g['direct']['direct'],trained_make=g['make']['make'])
        passed=all(x>=y for x,y in zip(z.values(),(.4,.4,.15,4,.75,.75,.75),strict=True))
        out.append(dict(condition=c,delay=delay,seed=s,**z,passed=passed))
        if s=='all':print(out[-1],flush=True)
    save(HERE/'gates.csv',out)
    selected=selection['selected']
    ok=any(r['passed'] for r in out if r['condition']==selected and r['delay']==128 and r['seed']=='all')
    res=dict(selected=selected,proceed=ok,plan=sha(HERE/'PLAN.md'),gates=sha(HERE/'gates.csv'),selection=sha(HERE/'selection.json'))
    dump(HERE/'decision.json',res)
    print('decision',res,flush=True)
    return res
def main():
    check_corpora()
    check_histories()
    dev=summarize('dev')
    pick=selection(dev)
    if (HERE/'selection.json').exists():assert pick==read(HERE/'selection.json')
    else:dump(HERE/'selection.json',pick)
    print('Selection',pick,flush=True)
    unlock()
    return decision(dev+summarize('test'),pick)
if __name__=='__main__':main()
