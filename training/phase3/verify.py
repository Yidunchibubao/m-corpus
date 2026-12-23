"""Reconcile summary tables with output counts and independent raw-file totals."""
from audit import *
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def close(a,b,eps=1e-7):assert abs(float(a)-float(b))<eps,(a,b)
def main():
    assert len(read('audit'))==12
    assert len(read('cells'))==24*3*4*8
    assert len(read('pairs'))==3*3*4*8
    levels={(int(r['delay']),r['arm']):r for r in read('overall_rates')}
    raw=collections.defaultdict(list)
    for f in (ROOT/'runs').glob('*/done.json'):
        d=get(f)
        for delay in DELAYS:
            for r in readrows(f.parent,delay):
                if r['word'] not in PL or r['test'] not in ['A','B'] or r['explicit']=='True':continue
                a=d['roles'][r['word']][0]
                if d['mode']=='local' and a!='X':a+='X'
                raw[delay,a,r['num']].append(r)
    for (delay,a),r in levels.items():
        sg=raw[delay,a,'SG']
        pl=raw[delay,a,'PL']
        assert len(sg)==len(pl)==(384 if a.startswith('B') else 192)
        close(r['SG'],st.mean(r['greedy']==r['word'] for r in sg))
        close(r['PL'],st.mean(r['greedy']==PL[r['word']] for r in pl))
        close(r['regular'],st.mean(r['greedy']==r['word']+'s' for r in pl))
        close(r['S'],st.mean(float(r['reg_nll']) for r in pl))
        close(r['SGcost'],st.mean(float(r['gold_nll']) for r in sg))
        close(r['pair'],st.mean(x['greedy']==x['word'] and y['greedy']==PL[x['word']] for x,y in zip(sg,pl)))
    for r in read('overall_effects'):
        d=int(r['delay'])
        for k in ['PB','PE','EB','PX']:
            close(r[k],float(levels[d,k[0]]['S'])-float(levels[d,k[1]]['S']))
        close(r['PE'],float(r['PB'])-float(r['EB']))
        rows=[row for row in read('transitions') if int(row['delay'])==d]
        assert sum(int(row['N']) for row in rows)==192
        for row in rows:
            k=dict(plural='PL',singular='retreat',regularized='regular',other='other')[row['P']]
            close(int(row['N'])/192,levels[d,'P'][k])
            close(sum(int(t['X_'+row['P']]) for t in rows)/192,levels[d,'X'][k])
    for r in read('crossed'):
        close(r['reg_PL'],levels[int(r['delay']),r['role']]['S'],.05)
    print('All raw counts, score contrasts and paired tables agree.')
if __name__=='__main__':main()
