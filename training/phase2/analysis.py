"""Phase 2 paired endpoint and trajectory analysis with exposure and score audit."""
from pathlib import Path
import json, math, hashlib, collections, statistics as st, csv, sys, itertools
root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
words=['child','mouse','foot','tooth']
doses=[16,32,64,128]
seeds=[307,359,419]
modes=['M','Shuffled']
def load(f):return json.loads(f.read_text())
def write(f,rows):
    if not rows:return
    with (out/(f+'.csv')).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def groups(rows,*keys):
    d=collections.defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    for k,v in sorted(d.items()):yield dict(zip(keys,k)),v
def agg(rows,keys,fields):
    return [dict(**m,**{k:st.mean(r[k] for r in rs) for k in fields}) for m,rs in groups(rows,*keys)]
def test(path,d,step):
    with (path/f'dose{d}.csv').open() as h:rs=list(csv.DictReader(h))
    assert len(rs)==896 and all(int(r['step'])==step for r in rs)
    return rs
def stats(rs):
    sg=[r for r in rs if r['num']=='SG'];pl=[r for r in rs if r['num']=='PL']
    assert len(sg)==len(pl)>0
    assert all(a['word']==b['word'] and a['test']==b['test'] for a,b in zip(sg,pl))
    assert all(a['explicit']==b['explicit'] and (a['explicit']=='True' or a['prefix']==b['prefix']) for a,b in zip(sg,pl))
    def mean(rows,k):return st.mean(float(r[k]) for r in rows)
    counts=collections.Counter('correct' if r['correct']=='1' else 'regular' if r['regular_hit']=='1' else
                'single' if r['greedy']==r['word'] else 'other' for r in pl)
    return dict(S=mean(pl,'reg_nll'),legal=mean(pl,'gold_nll'),sgNLL=mean(sg,'gold_nll'),sg=mean(sg,'correct'),
           both=st.mean(int(a['correct'])*int(b['correct']) for a,b in zip(sg,pl)),
           **{k:counts[k]/len(pl) for k in ['correct','regular','single','other']})
def metrics(r):
    return {k:r[k] for k in ('S','legal','sgNLL','sg','both','correct','regular','single','other')}
def get_rows(partial):
    scored=[];checks=[];audit=[];summ=[];pairs={};predictions=[]
    for mode,seed in itertools.product(modes,seeds):
        path=root/'base'/f'{mode}_{seed}'
        if not (path/'done.json').exists() and partial:continue
        base=load(path/'done.json')
        assert len(base['schedule'])==32 and base['steps']==2495
        if mode=='Shuffled':
            cmp=load(root/'base'/f'M_{seed}'/'done.json')
            for k in ['obj','subj']:
                assert base[k]['total']==cmp[k]['total'] and base[k]['plural']==cmp[k]['plural'] and base[k]['changed']>0
        for m,rs in groups(test(path,0,2495),'group','explicit'):
            ab=[r for r in rs if r['test']!='C']
            summ.append(dict(mode=mode,seed=seed,**m,**stats(ab)))
        replay=root/'branches'/f'{mode}_{seed}_replay.json'
        if not replay.exists() and partial:continue
        if mode=='Shuffled':
            other=load(root/'branches'/f'M_{seed}_replay.json')
            data=load(replay)
            assert data['raw_hash']==other['raw_hash']
            for k in ['obj','subj']:assert data[k]['plural']==other[k]['plural'] and data[k]['total']==other[k]['total']
        for cap,v in itertools.product(doses,range(4)):
            folder=root/'branches'/f'{mode}_{seed}_{v}_{cap}'
            if not (folder/'done.json').exists() and partial:continue
            info=load(folder/'done.json'); events=load(folder/'observed.json')
            assert info['steps']==512 and len(events)==cap and (folder/'end.pt').exists()
            assert hashlib.sha256(json.dumps(events,separators=(',',':')).encode()).hexdigest()==info['history_hash']
            order=[];texts=[]
            for i,rr in events.items():
                assert len(rr)==2 and sorted(r[-1][2][-1][-1] for r in rr)==['PL','SG']
                assert rr[0][4].rsplit(' ',1)[0]==rr[1][4].rsplit(' ',1)[0]
                for a,w,j,ix,t,m in rr:
                    assert int(i)==j*(512//cap) and info['arms'][w]==a
                    expected={'child':'children','mouse':'mice','foot':'feet','tooth':'teeth'}[w] if a=='P' else w
                    assert t.split()[-1]==expected+'.' and m[2][-1][1]==w
                    texts.append(t)
                order.append(rr[0][3])
            assert set(collections.Counter(order).values())=={cap//16} and len(set(order))==16
            p_pl=sum(rr[0][-1][2][-1][-1]=='PL' for rr in events.values())
            assert p_pl==(cap if mode=='M' else cap//2)
            if mode=='M':pairs[seed,v,cap]=texts
            else:assert pairs[seed,v,cap]==texts
            audit.append(dict(mode=mode,seed=seed,v=v,cap=cap,steps=info['steps'],P_PL_tags=p_pl,
                        E_PL_tags=cap-p_pl,seconds=info['seconds'],loss=info['loss'],peakMB=info['peakMB']))
            for d in (doses if cap==128 else [cap]):
                rs=test(folder,d,2495+d*(512//cap))
                for scheme in (['endpoint','trajectory'] if d==cap==128 else ['endpoint' if d==cap else 'trajectory']):
                    meta=dict(mode=mode,scheme=scheme,seed=seed,v=v,dose=d)
                    for fields,sub in groups(rs,'explicit','group'):
                        ab=[r for r in sub if r['test']!='C']
                        if fields['group']!='irregular':
                            checks.append(dict(**meta,**fields,**stats(ab)));continue
                        for w in words:
                            arm=info['arms'][w]
                            for label in ['AB','A','B','C']:
                                sel=[r for r in sub if r['word']==w and r['test'] in label]
                                scored.append(dict(**meta,explicit=fields['explicit'],test=label,word=w,arm=arm,**stats(sel)))
                            if fields['explicit']=='False' and arm=='P':
                                for r in ab:
                                    if r['num']=='PL' and r['word']==w:
                                        predictions.append(dict(**meta,word=w,test=r['test'],prefix=r['prefix'],greedy=r['greedy'],expected=r['expected']))
    write('origins',summ);write('audit',audit);write('cells',scored);write('P_outputs',predictions)
    write('quality',agg(checks,['mode','scheme','explicit','dose','group'],['sg','correct','both']))
    print('origins',len(summ)//6,'branches',len(audit))
    if not partial:assert len(audit)==96 and len(scored)==6144
    return scored
def contrasts(scored):
    final=[]
    for meta,rs in groups(scored,'mode','scheme','explicit','test','dose','seed','word'):
        if len(rs)!=4:continue
        v={r['arm']:r for r in rs}
        assert set(v)=={'P','E','B1','B2'}
        b={k:(v['B1'][k]+v['B2'][k])/2 for k in metrics(rs[0])}
        p,e=v['P'],v['E']
        rec=dict(**meta,PB=p['S']-b['S'],PE=p['S']-e['S'],EB=e['S']-b['S'],legalPB=p['legal']-b['legal'])
        for a,r in [('P',p),('E',e),('B',b)]:
            for k,x in metrics(r).items():
                rec[a+'_'+k]=x
        final.append(rec)
    if not final:return
    keys=list(final[0])[7:]
    assert keys[0]=='PB'
    write('pairs',final)
    write('strata',agg(final,['mode','scheme','explicit','test','dose'],keys))
    main=[r for r in final if r['explicit']=='False' and r['test']=='AB']
    dimensions=['mode','scheme','dose']
    for unit in ['seed','word']:write('by_'+unit,agg(main,dimensions+[unit],keys))
    full=agg(main,dimensions,keys)
    write('primary',full)
    for r in full:print(r['mode'],r['scheme'],r['dose'],*(round(r[k],3) for k in ('PB','PE','EB','P_regular','P_correct','P_single','P_other','P_sg','B_regular')))
    onset=[]
    for unit in [[],['seed'],['word'],['seed','word']]:
        tab=agg(main,dimensions+unit,keys)
        for meta,series in groups(tab,'mode','scheme',*unit):
            if len(series)!=4:continue
            series.sort(key=lambda r:r['dose'])
            def block(r):return r['PB']>0 and r['PE']>0 and r['P_regular']<r['B_regular']
            def first(pred,sustained):
                return next((s['dose'] for i,s in enumerate(series) if pred(s) and
                      (not sustained or all(pred(r) for r in series[i:]))),None)
            info=dict(seed='all',word='all');info.update(meta)
            info.update(first_block=first(block,False),sustained_block=first(block,True))
            for x in [50,80,90]:info['correct'+str(x)]=first(lambda r:r['P_correct']>=x/100,True)
            onset.append(info)
    write('onsets',onset)
if __name__=='__main__':contrasts(get_rows('--partial' in sys.argv))
