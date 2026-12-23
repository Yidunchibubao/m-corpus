"""Exploratory paired output comparison for the two label treatments."""
from audit import *
def outcome(r):
    if r['correct']=='1':return 'plural'
    if r['regular_hit']=='1':return 'regularized'
    if r['greedy']==r['word']:return 'singular'
    return 'other'
def main():
    actual=[]
    for seed in SEEDS:
        for v in range(4):
            a,b=[folder(seed,v,m) for m in MODES]
            w=next(w for w,role in get(a/'done.json')['roles'].items() if role=='P')
            assert get(b/'done.json')['roles'][w]=='X'
            for delay in DELAYS:
                for r,t in zip(readrows(a,delay),readrows(b,delay),strict=True):
                    if r['word']!=w or r['test']=='C' or r['explicit']!='False' or r['num']!='PL':continue
                    assert all(r[k]==t[k] for k in ['word','test','prefix','expected','num','explicit'])
                    actual.append(dict(delay=delay,seed=seed,v=v,word=w,context=r['prefix'],expected=r['expected'],
                        P_word=r['greedy'],X_word=t['greedy'],P=outcome(r),X=outcome(t)))
    assert len(actual)==576
    write('matched_outputs',actual)
    counts=[]
    for meta,rs in groups(actual,'delay'):
        assert len(rs)==192
        for a in ['plural','regularized','singular','other']:
            sub=[r for r in rs if r['P']==a]
            counts.append(dict(**meta,P=a,N=len(sub),
              **{'X_'+b:sum(r['X']==b for r in sub) for b in ['plural','regularized','singular','other']}))
    write('transitions',counts)
if __name__=='__main__':main()
