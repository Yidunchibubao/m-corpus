"""Seed-level descriptive sensitivity, with all seeds retained for the decision."""
from compare_order import *
def run():
    rows=[r for r in load('by_seed') if r['delay']=='128']
    seeds=sorted({r['seed'] for r in rows})
    assert len(seeds)==6
    held=[]
    data=load('cells')
    controls=load('controls')
    for excluded in seeds+['none']:
        obs=[r for r in rows if r['seed']!=excluded]
        def rate(g,key):return st.mean(float(r[key]) for r in obs if r['group']==g)
        values={g:rate(g,'direct') for g in ['dev','held','target']}
        values['items']=len({r['word'] for r in data if r['delay']=='128' and r['seed']!=excluded and r['group']=='target' and float(r['direct'])>0})
        values['solo']=rate('target','solo')
        for g in ['direct','make']:values['control_'+g]=st.mean(float(r[g]) for r in controls if r['delay']=='128' and r['seed']!=excluded and r['group']==g)
        passed=all(a>=b for a,b in zip(values.values(),(.40,.40,.15,4,.75,.75,.75),strict=True))
        held.append(dict(omitted=excluded,**values,passes=passed))
    assert held[-1]['passes']==json.loads((P/'decision.json').read_text())['proceed']
    write('leave_one_seed_out',held)
    counts=[]
    for label,rs in groups([r for r in load('examples') if r['delay']=='128'],['seed','group']):
        outcomes=collections.Counter(r['outcome'] for r in rs)
        counts.append(dict(**label,n=len(rs),first_V=sum(int(r['raw_V']) for r in rs),
            **{k:outcomes[k] for k in ['direct','end','make','wrong_make','wrong_start','other_after_V','adverb','along']}))
    write('seed_counts',counts)
    for k in ['dev','held','target']:
        vals=[r[k] for r in held[:-1]]
        print(k,round(min(vals)*100,2),round(max(vals)*100,2))
if __name__=='__main__':run()
