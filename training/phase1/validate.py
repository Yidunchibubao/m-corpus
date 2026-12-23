from design import *
import csv, statistics as st
CHECK_SEEDS=(73,97,113)
def score(rows):
    def mean(rs,k):return st.mean(float(r[k]) for r in rs)
    def subset(g,num):return [r for r in rows if r['group']==g and r['num']==num and r['explicit']=='False' and r['test'] in ('A','B')]
    irr,ctrl='irregular','control'
    bgsg=subset('positive','SG');bgpl=subset('positive','PL')
    p=subset(irr,'PL')
    return dict(target_sg=mean(subset(irr,'SG'),'correct'),control_sg=mean(subset(ctrl,'SG'),'correct'),
        control_pl=mean(subset(ctrl,'PL'),'correct'),overgen=mean(p,'regular_hit'),
        routing=st.mean(int(a['correct'])*int(b['correct']) for a,b in zip(bgsg,bgpl)),
        **{w:mean([r for r in p if r['word']==w],'regular_hit') for w in words[:4]})
def assess():
    results={}
    for seed in CHECK_SEEDS:
        folder=ROOT/f'check/s{seed}_e1_b32'
        info=json.loads((folder/'run.json').read_text())
        assert info['skips']==0 and info['steps']==2495
        with (folder/'dose32.csv').open() as f:
            results[seed]=score(list(csv.DictReader(f)))
    avg={k:st.mean(r[k] for r in results.values()) for k in results[73]}
    ok=min(avg['target_sg'],avg['control_sg'],avg['routing'])>=.80 and avg['control_pl']>=.75 and avg['overgen']>=.1 and sum(avg[w]>=.1 for w in words[:4])>=3
    out=dict(per_seed=results,mean=avg,passed=ok)
    print(out)
    (ROOT/'validation.json').write_text(json.dumps(out,indent=2))
    return ok
if __name__=='__main__':
    with cwd():
        import train as tr
        tr.crit,tr.tests=make('check')
        bg=tr.background()
        for seed in CHECK_SEEDS:
            if not (ROOT/f'check/s{seed}_e1_b32/run.json').exists():
                tr.run(seed,bg,1,32,ROOT/'check',True)
    assess()
