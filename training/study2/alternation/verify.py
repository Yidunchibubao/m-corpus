"""Independent readback of raw decisions, comparison scores and paired order counts."""
from design import HERE,SEEDS,TARGET,DUAL
from baseline import read,table,er
import statistics as st, math,collections
def main():
    out=HERE/'results'
    records=collections.defaultdict(list);paired=collections.defaultdict(list)
    for seed in SEEDS:
        for v in range(4):
            p=HERE/'runs'/f'{seed}_{v}'
            q=HERE/'swap'/p.name
            roles=read(p/'done.json')['roles']
            for d in (0,128):
                for x,y in zip(table(p/f'test{d}.csv'),table(q/f'test{d}.csv'),strict=True):
                    w=x['word']
                    if x['degree']!='1' or w not in DUAL+TARGET:continue
                    role=roles[w]
                    if role.startswith('B'):role='B'
                    records[d,role].append(x)
                    if role.startswith('Mix'):
                        records[d,'Mix'].append(x)
                        paired[d].append((x,y) if role=='MixA' else (y,x))
    def eq(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-9),(a,b)
    for r in table(out/'overall.csv'):
        if r['group'] not in ('target','dual'):continue
        a=records[int(r['delay']),r['arm']]
        eq(r['er'],st.mean(x['response']==er(x['word']) for x in a))
        eq(r['more'],st.mean(x['response']=='more '+x['word'] for x in a))
        eq(r['S'],st.mean(float(x['er_nll']) for x in a))
        for level in (5,10,20):
            eq(r[f'both{level:02}'],st.mean(max(float(x['er_nll']),float(x['more_nll']))<=math.log(100/level) for x in a))
    for r in table(out/'swap_overall.csv'):
        pairs=paired[int(r['delay'])]
        assert len(pairs)==384
        eq(r['follow'],st.mean(x['response']==er(x['word']) and y['response']=='more '+y['word'] for x,y in pairs))
        eq(r['reverse'],st.mean(y['response']==er(y['word']) and x['response']=='more '+x['word'] for x,y in pairs))
    print('OK: raw outputs, thresholds and order-paired counts.')
if __name__=='__main__':main()
