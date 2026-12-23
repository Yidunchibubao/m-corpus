"""Additional post hoc checks. Does more P exposure replace all singulars with plurals?"""
from analysis import *
forms=dict(child='children',mouse='mice',foot='feet',tooth='teeth')
def confusion(rs):
    sg=[r for r in rs if r['num']=='SG']
    pl=[r for r in rs if r['num']=='PL']
    assert len(sg)==len(pl)>0
    return dict(false_plural=st.mean(r['greedy']==forms[r['word']] for r in sg),
                correct_sg=st.mean(int(r['correct']) for r in sg),
                correct_pl=st.mean(int(r['correct']) for r in pl),
                same_word=st.mean(a['greedy']==b['greedy'] for a,b in zip(sg,pl)),
                pair=st.mean(int(a['correct'])*int(b['correct']) for a,b in zip(sg,pl)),
                nll_advantage=st.mean(float(r['reg_nll'])-float(r['gold_nll']) for r in pl))
def main():
    rows=[]
    for f in sorted((root/'branches').glob('*/done.json')):
        cfg=load(f)
        w=next(w for w,a in cfg['arms'].items() if a=='P')
        cap=cfg['dose']
        for d in doses if cap==128 else [cap]:
            data=[r for r in test(f.parent,d,2495+d*(512//cap)) if r['word']==w and r['test']!='C']
            for sx in ('endpoint','trajectory'):
                if (sx=='endpoint' and d!=cap) or (sx=='trajectory' and cap!=128):continue
                for ex in ['True','False']:
                    info=dict(mode=cfg['mode'],scheme=sx,dose=d,seed=cfg['seed'],word=w,explicit=ex)
                    rows.append(dict(**info,**confusion([r for r in data if r['explicit']==ex])))
    write('number_raw',rows)
    means=agg(rows,['mode','scheme','explicit','dose'],list(rows[0])[6:])
    write('number_check',means)
    for r in means:
        if r['explicit']=='False' and r['scheme']=='endpoint':print(r)
if __name__=='__main__':main()
