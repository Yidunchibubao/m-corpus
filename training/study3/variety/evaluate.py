"""Lock development results before reading the held and target panels."""
from mixed import *
import score as sc
import statistics as st
sc.HOME=DEST
def pool(rows,keys):
    fields=['batch','seed','delay','group','word']
    result=[]
    for label,sub in group(rows,fields):
        assert len(sub)==2 and {r['rep'] for r in sub}==set(REPS)
        result.append(dict(**label,**{k:st.mean(r[k] for r in sub) for k in keys}))
    return result
def summary(rows,controls):
    pooled=pool(rows,['direct','solo'])
    shared=pool(controls,['direct','make'])
    gates=[]
    for b in ['first','second','all']:
        for d in [0,128]:
            def keep(r):return (b=='all' or b==r['batch']) and r['delay']==d
            sub=[r for r in pooled if keep(r)]
            def rate(data,g,key):return st.mean(r[key] for r in data if r['group']==g and keep(r))
            dev=rate(sub,'dev','direct')
            direct=rate(shared,'direct','direct');make=rate(shared,'make','make')
            dev_ok=dev>=.4 and min(direct,make)>=.75
            rec=dict(batch=b,delay=d,dev=dev,control_D=direct,control_M=make,dev_pass=dev_ok)
            if any(r['group']=='held' for r in sub):
                h=rate(sub,'held','direct');t=rate(sub,'target','direct');solo=rate(sub,'target','solo')
                n=len({r['word'] for r in sub if r['group']=='target' and r['direct']>0})
                rec.update(held=h,target=t,items=n,solo=solo,passed=dev_ok and h>=.4 and t>=.15 and n>=4 and solo>=.75)
            gates.append(rec)
    return gates
sc.summary=summary
def counts(cells):
    out=[]
    for lab,rs in group(cells,['delay','group']):
        out.append(dict(**lab,trials=len(rs)*16,**{k:round(sum(r[k]*16 for r in rs)) for k in
              ['direct','make','raw_V','end','along','adverb','other_after_V','wrong_make','wrong_start']}))
    for r in out:
        assert r['trials']==sum(r[k] for k in ['direct','make','end','along','adverb','other_after_V','wrong_make','wrong_start'])
    save(DEST/'counts.csv',out)
def main():
    verify_config()
    validate(True)
    assert sha(DEST/'planned_check.csv')==sha(DEST/'observed_check.csv')
    controls=sc.dev_only()
    obj=net.setup(0)[0].eval()
    if '--reuse' not in sys.argv:sc.unlock(obj)
    cells=sc.extract(obj)
    gates=summary(cells,controls)
    assert all(all(str(r[k])==v for k,v in dev.items()) for r,dev in zip(gates,table(DEST/'dev_gates.csv'),strict=True))
    save(DEST/'gates.csv',gates)
    save(DEST/'by_seed.csv',agg(cells,['seed','delay','group'],list(cells[0])[7:]))
    save(DEST/'by_word.csv',agg(cells,['word','delay','group'],list(cells[0])[7:]))
    save(DEST/'by_version.csv',agg(cells,['seed','rep','delay','group'],list(cells[0])[7:]))
    counts(cells)
    dump(DEST/'decision.json',dict(criterion=gates[-1],proceed=gates[-1]['passed'],gates=sha(DEST/'gates.csv'),plan=sha(DEST/'PLAN.md')))
    print('Decision',gates[-1])
if __name__=='__main__':main()
