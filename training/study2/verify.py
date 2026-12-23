"""Independent raw-score parity and exposure checks."""
from effects import *
def agree(a,b):
    assert abs(float(a)-float(b))<1e-6,(a,b)
def main(low=False):
    prefix='low_' if low else ''
    paths=ROOT/'morph'/'low' if low else RUNS
    meta=read(DATA/'meta.json')
    assert sha(DATA/'background.jsonl')==meta['background_sha']
    assert sha(CACHE)==meta['clean_sha']
    counts=collections.Counter()
    for s in (DATA/'background.jsonl').read_text(encoding='utf8').splitlines():
        i,t,m=json.loads(s)
        assert not LEAK.search(t)
        counts['words']+=len(t.split())
        if m:
            a,v,w,d=m
            assert w not in FOCUS
            assert [t,m]==row(w,a,v,'base' if not d else ('more' if w in AN else 'er'))
            counts['generated']+=1
        else:counts['natural']+=1
    assert all(meta[k]==n for k,n in counts.items())
    assert len(table(RESULT/(prefix+'audit.csv')))==12
    db=collections.defaultdict(list)
    for path in paths.glob('*/done.json'):
        cfg=read(path)
        for d in (0,128):
            for r in table(path.parent/f'test{d}.csv'):
                w=r['word']
                if w not in TARGET+DUAL:continue
                arm=cfg['roles'][w][0]
                if cfg['mode']=='local' and arm!='X':arm+='X'
                db[cls(w),d,arm,int(r['degree'])].append(r)
    for r in table(RESULT/(prefix+'overall_rates.csv')):
        a,b=[db[r['group'],int(r['delay']),r['arm'],n] for n in [0,1]]
        assert len(a)==len(b)==(384 if r['group']=='target' else 192)*(2 if r['arm'][0]=='B' else 1)
        agree(r['er'],st.mean(t['response']==er(t['word']) for t in b))
        agree(r['more'],st.mean(t['response']=='more '+t['word'] for t in b))
        agree(r['base'],st.mean(t['response']==t['word'] for t in a))
        agree(r['S'],st.mean(float(t['er_nll']) for t in b))
        agree(r['double'],st.mean(t['response']=='more '+er(t['word']) for t in b))
        agree(r['pair'],st.mean(t['response']==t['word'] and u['response']=='more '+u['word'] for t,u in zip(a,b)))
    print('Exposure, role counts, scores, raw responses and paired rates agree.')
if __name__=='__main__':
    import sys
    main('--low' in sys.argv)
