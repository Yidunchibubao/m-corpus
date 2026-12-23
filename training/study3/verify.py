"""Raw readback independent of contrast aggregation."""
from assess import *
def eq(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1e-7),(x,y)
def main():
    meta=read(DATA/'manifest.json')
    ct=collections.Counter()
    with (DATA/'background.jsonl').open(encoding='utf8') as h:
        for l in h:
            source,t,m=json.loads(l)
            assert not LEAK.search(t)
            if m:
                a,b,modal,w,k=m
                assert w in D+M
                fmt={'single':'solo','joint':'joint','cause':'direct' if w in D else 'make'}[k]
                assert item(w,a,b,modal,fmt)==[t,m]
            ct['generated' if m else 'natural']+=1
            ct['all_words']+=len(t.split())
    assert all(meta[k]==val for k,val in ct.items())
    tests=read(DATA/'tests.json')
    assert len(set(TRAIN))==16
    assert len(set((a,b,m) for tag,a,b,m in TEST))==16
    assert not set((a,b,m) for tag,a,b,m in TEST).intersection(TRAIN)
    assert not set((b,m) for _,b,m in TRAIN).intersection(SOLO)
    rdb=collections.defaultdict(list)
    done=list((ROOT/'runs').glob('*/done.json'))
    assert len(done)==24
    for path in done:
        cfg=read(path)
        for d in [0,128]:
            rows=table(path.parent/f'test{d}.csv')
            for r in rows:
                w=r['word']
                if w not in T:continue
                role=cfg['roles'][w]
                if cfg['mode']=='local' and role!='X':role+='X'
                rdb[d,role,r['prompt']].append(r)
    def correct(r,k):return r['raw'].startswith(tests[int(r['id'])][k])
    for r in table(OUT/'overall_rates.csv'):
        a,b,c,s=[rdb[int(r['delay']),r['arm'],k] for k in ['cause','open','joint','solo']]
        assert len(a)==len(b)==len(c)==len(s)==384
        eq(r['direct'],st.mean(correct(x,'direct') for x in a))
        eq(r['make'],st.mean(correct(x,'make') for x in a))
        eq(r['solo'],st.mean(correct(x,'solo') for x in s))
        eq(r['S'],st.mean(float(x['direct_nll']) for x in a))
        eq(r['pair'],st.mean(correct(x,'make') and correct(y,'joint') for x,y in zip(b,c)))
        eq(r['other'],sum(float(r[k]) for k in ['no_patient','make_other_verb','make_other_object','direct_other_end','unclassified']))
        part=next(x for x in table(OUT/'parts.csv') if x['group']=='target' and x['arm']==r['arm'] and x['delay']==r['delay'])
        assert abs(float(r['S'])-float(part['first_V'])-float(part['finish_object']))<.05
    for r in table(OUT/'overall_effects.csv'):
        eq(float(r['PE_S'])+float(r['EB_S']),r['PB_S'])
        eq(float(r['PJ_S'])+float(r['JB_S']),r['PB_S'])
    print('Verified background counts, held-out probes, raw rates, decompositions and contrast identities.')
if __name__=='__main__':main()
