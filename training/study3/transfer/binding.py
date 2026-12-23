"""Exploratory conditional token checks. Run only after main evaluation."""
from experiment import *
from assess import agg
import statistics as st
@torch.no_grad()
def route_test(obj,c,seed):
    cases=[]
    for t in read(HERE/c/'dev'/'tests.json')+read(HERE/c/'test'/'tests.json'):
        if t['test']=='S':continue
        a,b,modal,w,_=t['cm']
        # Supply a grammatical frame up to the lexical verb. Keep the event and modal.
        for role,q,prefix in [
            ('single',[None,b,modal,w,'single'],f'{b} {modal} '),
            ('joint',t['jm'],f'{a} and {b} {modal} '),
            ('make',t['cm'],f'{a} {modal} make {b} '),
            ('direct',t['cm'],f'{a} {modal} ')]:
            cases.append((net.mp(q)+net.tokens(prefix),w,t['group'],role,t['test']))
    rows=[]
    for i in range(0,len(cases),512):
        sub=cases[i:i+512]
        x,_=net.batch([(ids,[-1]*len(ids)) for ids,*_ in sub],32)
        pos=torch.tensor([len(r[0])-1 for r in sub],device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            z=obj(x)[torch.arange(len(sub),device='cuda'),pos].float().softmax(-1).cpu().numpy()
        for (_,w,g,role,test),p in zip(sub,z,strict=True):
            rows.append(dict(condition=c,seed=seed,group=g,word=w,frame=role,test=test,
                top=int(p.argmax()==net.SURFACE[w]),prob=float(p[net.SURFACE[w]])))
    return rows
@torch.no_grad()
def probes(obj,condition,seed):
    inputs=[]
    meta=[]
    for t in read(HERE/condition/'dev'/'tests.json')+read(HERE/condition/'test'/'tests.json'):
        if t['test']=='S':continue
        a,b,modal,w,rel=t['cm']
        # Swap only the patient within the same set. Each new patient differs from causer.
        pool=NAMES[4:8] if b in NAMES[4:8] else NAMES[12:16] if b in NAMES[12:16] else [v for v in NAMES if v!=a]
        d=pool[(pool.index(b)+1)%len(pool)]
        if d==a:d=pool[(pool.index(b)+2)%len(pool)]
        assert d!=a and d!=b
        for x in [b,d]:
            ids=net.mp([a,x,modal,w,rel])+net.tokens(f'{a} {modal} {w} {x}')
            assert ids[-3:]==[net.SURFACE[w],32,net.SURFACE[x]]
            inputs.append((ids,[-1]*len(ids)))
        meta.append(dict(condition=condition,seed=seed,group=t['group'],word=w,test=t['test'],original=b,swap=d,correct=net.SURFACE[b],foil=net.SURFACE[d]))
    records=[]
    for start in range(0,len(inputs),512):
        sub=inputs[start:start+512]
        x,_=net.batch(sub,32)
        n=len(sub[0][0])
        assert all(len(a)==n for a,q in sub)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=obj(x)[:,n-4:n].float()
        z=logits.softmax(-1).cpu().numpy()
        for j in range(0,len(sub),2):
            r=meta[(start+j)//2]
            v=net.SURFACE[r['word']]
            b,d=r['correct'],r['foil']
            p,q=z[j:j+2]
            vs,after,after_space,end=p
            mass=float(vs[v])*float(after[32])*float(after_space[b])*float(end[46])
            top=[int(s.argmax()) for s in p]
            def token(idx):return net.BACK.get(idx,f'#{idx}')
            records.append(dict(**r,p_v=float(vs[v]),p_space=float(after[32]),p_period=float(after[46]),
                p_name=float(after_space[b]),p_stop=float(end[46]),mass=mass,
                picked_v=int(top[0]==v),picked_space=int(top[1]==32),picked_name=int(top[2]==b),
                complete_if_v=int(top[1:]==[32,b,46]),complete_if_space=int(top[2:]==[b,46]),
                swap_both=int(top[2]==b and q[2].argmax()==d),
                swap_gain=(float(p[2,b]-p[2,d])+float(q[2,d]-q[2,b]))/2,
                actual_start=token(top[0]),after_v=token(top[1]),after_space=token(top[2])))
    return records
def main():
    obj=net.setup(0)[0].eval()
    rows=[]
    recall=[]
    for c,s in itertools.product(CONDITIONS,SEEDS):
        obj.load_state_dict(torch.load(HERE/c/'base'/str(s)/'origin.pt',map_location='cpu',weights_only=True)[0])
        rows.extend(probes(obj,c,s))
        recall.extend(route_test(obj,c,s))
    save(HERE/'recall.csv',agg(recall,['condition','group','frame'],['top','prob']))
    save(HERE/'recall_cells.csv',agg(recall,['condition','group','frame','word','seed','test'],['top','prob']))
    save(HERE/'binding_raw.csv',rows)
    keys=list(rows[0])[9:-3]
    assert keys[0]=='p_v'
    cells=agg(rows,['condition','group','word','seed'],keys)
    summary=agg(cells,['condition','group'],keys)
    save(HERE/'binding.csv',summary)
    save(HERE/'binding_seeds.csv',agg(cells,['condition','group','seed'],keys))
    orig=assess.table(HERE/'all_means.csv')
    for r in summary:
        ref=next(x for x in orig if all(x[k]==r[k] for k in ['condition','group']))
        assert abs(float(ref['p_direct'])-r['mass'])<.001
        print(r['condition'],r['group'],*[round(r[k],4) for k in keys])
if __name__=='__main__':main()
