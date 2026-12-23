from analyze import *
def ordering(seed,v):
    p,q=[HERE/f/f'{seed}_{v}' for f in ('runs','swap')]
    g,h=[read(r/'done.json') for r in (p,q)]
    assert all(g[k]==h[k] for k in ['seed','rotation','roles','steps','background_seed'])
    assert sum(g['tokens'])==sum(h['tokens'])
    assert sha(q/'observed.json')==h['history_sha']
    a,b=[read(r/'observed.json') for r in (p,q)]
    assert list(a)==list(b)
    changed=[]
    for k in a:
        assert collections.Counter(r['kind'] for r in a[k])==collections.Counter(r['kind'] for r in b[k])
        for x,y in zip(a[k],b[k],strict=True):
            if x!=y:
                assert x['word']==y['word'] and g['roles'][x['word']].startswith('Mix')
                assert {x['kind'],y['kind']}=={'more','er'}
                changed.append((int(k),x['word']))
    assert len(changed)==4 and sorted(set(k for k,w in changed))[-1]==248
    early=min(k for k,w in changed)
    assert early in (232,216,200)
    for w in FOCUS:
        def seq(hist):return [(r['text'],tuple(r['m'])) for rs in hist.values() for r in rs if r['word']==w]
        assert sorted(seq(a))==sorted(seq(b))
    yield dict(seed=seed,v=v,earlier=early,last=248,changed=len(changed),token_sum=sum(h['tokens']))
    for d in [0,128]:
        aa,bb=[checked(r/f'test{d}.csv') for r in (p,q)]
        for x,y in zip(aa,bb,strict=True):
            w=x['word'];arm=g['roles'].get(w,'')
            if not arm.startswith('Mix') or x['degree']!='1':continue
            f,t=(x,y) if arm=='MixA' else (y,x)
            def prob(r,k):return math.exp(-float(r[k+'_nll']))
            def both(r):return int(min(prob(r,'er'),prob(r,'more'))>=.10)
            yield dict(delay=d,seed=seed,v=v,word=w,prefix=x['prefix'],original=arm,
                er_last_response=f['response'],more_last_response=t['response'],
                er_last_er=int(f['category']=='er'),more_last_er=int(t['category']=='er'),
                er_last_more=int(f['category']=='more'),more_last_more=int(t['category']=='more'),
                er_last_pe=prob(f,'er'),more_last_pe=prob(t,'er'),er_last_pm=prob(f,'more'),more_last_pm=prob(t,'more'),
                er_last_both=both(f),more_last_both=both(t),both_orders=both(f)*both(t),
                follow=int(f['category']=='er' and t['category']=='more'),
                reverse=int(f['category']=='more' and t['category']=='er'),
                switched=int(f['category']!=t['category']))
def main():
    auditrows=[];pairs=[]
    for s in SEEDS:
        for v in range(4):
            results=ordering(s,v)
            auditrows.append(next(results))
            pairs.extend(results)
    assert len(pairs)==768
    save('swap_audit',auditrows);save('swap_pairs',pairs)
    for label,keys in [('overall',[]),('seed',['seed']),('word',['word']),('start',['original'])]:
        tab=means(pairs,['delay']+keys,list(pairs[0])[8:])
        save('swap_'+label,tab)
        if label=='overall':print(tab)
if __name__=='__main__':main()
