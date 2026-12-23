"""Audit exposure histories, validate generations and split whole-sentence costs."""
from experiment import *
from assess import group,agg,metrics,checked,table
import statistics as st
import math
def classify(r,t):
    if r['decision']!='other':return r['decision']
    a,b,modal,w,_=t['cm']
    raw=r['raw']
    prefix=f'{a} {modal} '
    if raw.startswith(prefix+w+'.'):return 'no_patient'
    if raw.startswith(prefix+w+' '):return 'wrong_finish'
    if raw.startswith(prefix+'make '+b+' '):return 'make_wrong_finish'
    if raw.startswith(prefix+'make '):return 'make_wrong_patient'
    return 'other_start'
@torch.no_grad()
def score(obj,tests):
    # Preserve the order and batch sizes of the original scorer.
    spans=[];out={}
    for i,t in enumerate(tests):
        if t['test']=='S':
            _,b,modal,w,_=t['sm']
            cases=[(b+' '+modal+' ',t['sm'],['solo'])]
        else:
            a,b,modal,w,_=t['cm']
            cases=[(a+' '+modal+' ',t['cm'],['direct','make']),(a+' ',t['cm'],['direct','make','joint']),(a+' ',t['jm'],['joint','direct','make'])]
        for j,(prefix,meaning,forms) in enumerate(cases):
            for k in forms:
                p=net.mp(meaning)+net.tokens(prefix)
                s=net.tokens(t[k][len(prefix):])
                spans.append((i,j,k,p+s[:-1],[-1]*(len(p)-1)+s))
    for h in range(0,len(spans),512):
        sub=spans[h:h+512]
        x,y=net.batch([(a,b) for i,j,k,a,b in sub],32)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=net.fn.cross_entropy(obj(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
        first=loss.gather(1,y.ne(-1).int().argmax(1,keepdim=True)).flatten().tolist()
        totals=loss.sum(1).tolist()
        for (i,j,k,a,b),v,n in zip(sub,first,totals,strict=True):
            if j==0 and k!='solo':out[i,k]=(v,n)
    return out
def history(root,seed):
    p=root/'base'/str(seed)
    cfg=read(p/'done.json')
    log=read(p/'observed.json')
    assert cfg['history']==sha(p/'observed.json') and cfg['background']==sha(root/'dev'/'background.jsonl')
    assert len(log)==32 and all(len(r)==16 for r in log.values())
    for w in m.F:
        assert sorted(t for rows in log.values() for t,q in rows if q[3]==w and q[-1]=='single')==sorted([item(w,*f,'solo')[0] for f in TRAIN]*2)
    return cfg['history'],cfg['steps']
def review(full):
    cells=[];outputs=[];diffs=[];hist={}
    assert read(HERE/'checks.json')['matched_M']
    obj=net.setup(0)[0].eval()
    for c,seed in itertools.product(CONDITIONS,SEEDS):
        root=HERE/c
        token=history(root,seed)
        assert hist.setdefault(seed,token)==token
        obj.load_state_dict(torch.load(root/'base'/str(seed)/'origin.pt',map_location='cpu',weights_only=True)[0])
        for panel in (['dev','test'] if full else ['dev']):
            config(c,panel)
            p=root/('base' if panel=='dev' else 'test')/str(seed)
            tests=read(net.DATA/'tests.json')
            rs=checked(p,0)
            parts=score(obj,tests)
            for fields,sub in group(rs,['group','word']):
                detail=[]
                for r in sub:
                    if r['prompt']!='cause':continue
                    i=int(r['id'])
                    v,n=parts[i,'direct']
                    mk,nm=parts[i,'make']
                    diffs.extend([abs(n-float(r['direct_nll'])),abs(nm-float(r['make_nll']))])
                    t=tests[i];q=classify(r,t)
                    detail.append(dict(condition=c,seed=seed,**fields,id=i,test=r['test'],raw=r['raw'],expected=t['direct'],
                        outcome=q,first_cost=v,finish_cost=n-v,p_start=math.exp(-v),p_finish=math.exp(v-n),
                        p_make_start=math.exp(-mk),p_direct=math.exp(-n),p_make=math.exp(-nm)))
                outputs.extend(detail)
                z=metrics(sub)
                for k in ['first_cost','finish_cost','p_start','p_finish','p_make_start']:
                    z[k]=st.mean(r[k] for r in detail)
                for k in ['no_patient','wrong_finish','make_wrong_finish','make_wrong_patient','other_start']:
                    z[k]=st.mean(r['outcome']==k for r in detail)
                assert abs(sum(z[k] for k in ['no_patient','wrong_finish','make_wrong_finish','make_wrong_patient','other_start'])-z['other'])<1e-7
                cells.append(dict(condition=c,seed=seed,**fields,**z))
    assert max(diffs)<.001
    label='all' if full else 'dev'
    dump(HERE/(label+'_check.json'),dict(scores=len(diffs),max_diff=max(diffs),training=hist))
    def export(f,rows):save(HERE/(label+'_'+f+'.csv'),rows)
    export('outputs',outputs)
    export('cells',cells)
    keys=list(cells[0])[4:]
    a=agg(cells,['condition','group'],keys)
    seeds=agg(cells,['condition','group','seed'],keys)
    export('seeds',seeds)
    export('means',a)
    export('words',agg(cells,['condition','group','word'],keys))
    for r in a:print(r['condition'],r['group'],*[round(r[k],4) for k in ['direct','make','solo','p_start','p_finish','p_direct','no_patient']])
    if not full:return
    gates=[]
    for c,s in itertools.product(CONDITIONS,SEEDS+['all']):
        sub=[r for r in cells if r['condition']==c and (s=='all' or s==r['seed'])]
        t={r['group']:r for r in agg(sub,['group'],keys)}
        n=len({r['word'] for r in sub if r['group']=='target' and r['direct']>0})
        vals=dict(dev=t['dev']['direct'],held=t['held']['direct'],solo=t['target']['solo'],direct=t['target']['direct'],
             items=n,trained_direct=t['direct']['direct'],trained_make=t['make']['make'])
        ok=all(x>=y for x,y in zip(vals.values(),(.40,.40,.75,.15,4,.75,.75),strict=True))
        gates.append(dict(condition=c,seed=s,**vals,passed=ok))
    export('gates',gates)
    pairs=[]
    for label2,sub in group(seeds,['seed','group']):
        by={r['condition']:r for r in sub}
        pairs.append(dict(**label2,**{k:by['mixed'][k]-by['fixed'][k] for k in keys}))
    export('paired',pairs)
    print(gates[-1])
if __name__=='__main__':review({'dev':False,'all':True}[sys.argv[1]])
