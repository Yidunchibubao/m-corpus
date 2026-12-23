from analysis import *
from diagnostic import confusion
def endpoint_metrics(rows):
    return {**stats(rows),**confusion(rows)}
def main():
    early=[];order=[];aud=[]
    for seed in seeds:
        for v in range(4):
            e=root/'early'/f'M_{seed}_{v}_128'
            parent=root/'branches'/e.name
            hist=load(parent/'done.json')
            match=load(e/'done.json')
            first,second=[test(path,16,2559) for path in (parent,e)]
            changed=[a for a,b in zip(first,second) if a['greedy']!=b['greedy']]
            assert len(changed)==match['changed_outputs']
            neutral=[r for r in changed if r['word'] in words and r['test']!='C' and r['explicit']=='False']
            retry=root/'early_retry'/e.name
            repeated=''
            if (retry/'done.json').exists():
                repeated=all(test(e,d,2495+4*d)==test(retry,d,2495+4*d) for d in [1,2,4,8,12,16])
            aud.append(dict(seed=seed,v=v,**match,neutral_changes=len(neutral),
                neutral_P_changes=sum(hist['arms'][r['word']]=='P' for r in neutral),retry_identical=repeated))
            for d in [1,2,4,8,12,16,32,64,128]:
                rs=test(e if d<16 else parent,d,2495+4*d)
                for w in words:
                    selected=[r for r in rs if r['test']!='C' and r['word']==w and r['explicit']=='False']
                    early.append(dict(seed=seed,v=v,word=w,arm=hist['arms'][w],dose=d,**endpoint_metrics(selected)))
            o=root/'order'/f'{seed}_{v}'
            cfg=load(o/'done.json')
            obs=load(o/'observed.json')
            assert len(obs)==32
            for w in words:
                rows=[r for b in obs.values() for r in b if r[0]==w]
                assert len(rows)==len({r[2] for r in rows})==32
                assert sum(r[3][2][-1][-1]=='PL' for r in rows)==16
                for d in [16,32]:
                    data=test(o,d,2495+16*d)
                    for ex in ('False','True'):
                        rs=[r for r in data if r['word']==w and r['explicit']==ex and r['test']!='C']
                        order.append(dict(seed=seed,v=v,condition=cfg['cond'][w],word=w,dose=d,explicit=ex,**endpoint_metrics(rs)))
    write('early_check',aud)
    write('early_cells',early);write('order_cells',order)
    mets=list(early[0])[5:]
    tab=agg(order,['explicit','dose','condition'],mets)
    write('order_summary',tab)
    for r in tab:
        if r['explicit']=='False' and r['dose']==32:print(r)
    write('order_seeds',agg(order,['seed','explicit','dose','condition'],mets))
    pp=[]
    for meta,rows in groups(early,'seed','word','dose'):
        assert len(rows)==4
        v={r['arm']:r for r in rows}
        p=v['P'];e=v['E']
        b={k:.5*(v['B1'][k]+v['B2'][k]) for k in mets}
        pp.append(dict(**meta,PB=p['S']-b['S'],PE=p['S']-e['S'],EB=e['S']-b['S'],B_regular=b['regular'],
            legalPB=p['legal']-b['legal'],**{k:p[k] for k in mets}))
    write('early_pairs',pp)
    overall=agg(pp,['dose'],list(pp[0])[3:])
    write('early_summary',overall)
    bad={a['seed'] for a in aud if not a['match']}
    strict=agg([r for r in pp if r['seed'] not in bad],['dose'],list(pp[0])[3:])
    assert strict
    write('early_matched',strict)
    leave=[]
    for word in words:
        tab=agg([r for r in pp if r['word']!=word],['dose'],list(pp[0])[3:])
        leave.extend(dict(omitted=word,**r) for r in tab)
    write('early_leave_one_out',leave)
    for r in overall:print('early',r['dose'],*(round(r[k],4) for k in ['PB','PE','regular','B_regular','correct','sg','pair']))
if __name__=='__main__':main()
