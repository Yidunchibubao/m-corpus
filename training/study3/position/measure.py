"""Score fixed prompts at two checkpoints and time-cue diagnostics at delay."""
from train_position import *
from audit_position import audit_bg,audit_runs
from assess import checked,agg,metrics,group
import statistics as st
def classify(r,t):
    if r['decision'] in ('direct','make'):return r['decision']
    a,b,u,w,k=t['cm']
    y=r['raw']
    x=f'{a} {u} {w}'
    if y.startswith(x+'.'):return 'stop'
    if any(y.startswith(x+' '+adv+'.') for adv in TIMES):return 'adverb'
    if y.startswith(x+' '):return 'other_after_verb'
    return 'other_start'
@torch.no_grad()
def conditional(obj,tests,advs):
    # Compute exact candidate probabilities conditional on supplied V, including final period.
    spans=[];out=[]
    for t in tests:
        a,b,u,w,k=t['cm']
        for time in advs:
            p=net.mp(t['cm']+([time] if time else []))+net.tokens(f'{a} {u} {w}')
            cand={'end':'.','object':' '+b+'.',**{x:' '+x+'.' for x in TIMES}}
            out.append(dict(tag=time or 'plain'))
            for key,text in cand.items():
                ss=net.tokens(text)
                spans.append((len(out)-1,key,p+ss[:-1],[-1]*(len(p)-1)+ss))
    for start in range(0,len(spans),512):
        sub=spans[start:start+512]
        x,y=net.batch([(x,y) for _,_,x,y in sub],32)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=obj(x)
            loss=net.fn.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
        is_top=(logits.argmax(-1).eq(y)|y.eq(-1)).all(1).tolist()
        nll=loss.sum(1).tolist()
        for (idx,key,_,_),n,top in zip(sub,nll,is_top,strict=True):
            out[idx]['p_'+key]=math.exp(-n)
            out[idx]['top_'+key]=int(top)
    measures=[]
    for r in out:
        q=dict(tag=r['tag'],p_stop=r['p_end'],p_object=r['p_object'],p_adverb=sum(r['p_'+x] for x in TIMES),
               top_stop=r['top_end'],top_object=r['top_object'],top_adverb=sum(r['top_'+x] for x in TIMES))
        assert q['p_stop']+q['p_object']+q['p_adverb']<1.0001
        assert q['top_stop']+q['top_object']+q['top_adverb']<=1
        measures.append(q)
    return measures
def run():
    audit_bg();audit_runs()
    assess.DATA=SHARED
    tests=read(SHARED/'tests.json')
    obj=net.setup(0)[0].eval()
    examples=[];cond=[];cells=[];controls=[]
    for seed,rep,d in itertools.product(SEEDS,REPS,[0,128]):
        p=LOC/rep/'base'/str(seed)
        rows=checked(p,d)
        pos=read(p/'labels.json')
        cfg=dict(seed=seed,rep=rep,delay=d)
        for label,sub in group(rows,['group','word']):
            w=label['word']
            scores=metrics(sub)
            if w not in m.F:
                controls.append(dict(**cfg,**label,**scores))
                continue
            e=collections.Counter()
            for r in sub:
                if r['prompt']!='cause':continue
                t=tests[int(r['id'])];k=classify(r,t)
                examples.append(dict(**cfg,**label,position=pos[w],test=t['test'],id=r['id'],raw=r['raw'],outcome=k,
                      direct_nll=r['direct_nll'],make_nll=r['make_nll']))
                e[k]+=1
            assert sum(e.values())==16
            scores.update({k:e[k]/16 for k in ['stop','adverb','other_after_verb','other_start']})
            scores['first_V']=sum(scores[k] for k in ['direct','stop','adverb','other_after_verb'])
            cells.append(dict(**cfg,**label,position=pos[w],**scores))
        src=torch.load(p/('origin.pt' if d else 'immediate.pt'),weights_only=True,map_location='cpu')
        obj.load_state_dict(src[0] if d else src)
        focus=[(i,t) for i,t in enumerate(tests) if t['test']!='S' and t['word'] in m.F]
        cues=[None]+(TIMES if d else [])
        detail=conditional(obj,[t for i,t in focus],cues)
        for j,r in enumerate(detail):
            i,t=focus[j//len(cues)]
            w=t['word']
            cond.append(dict(**cfg,group=t['group'],word=w,position=pos[w],id=i,**r))
    assert len(cells)==192 and len(examples)==3072 and len(cond)==9216
    save(LOC/'examples.csv',examples)
    save(LOC/'forced.csv',cond)
    force_keys=list(cond[0])[8:]
    assert force_keys[0]=='p_stop'
    index={(r['seed'],r['rep'],r['delay'],r['word']):r for r in agg([r for r in cond if r['tag']=='plain'],['seed','rep','delay','word'],force_keys)}
    for r in cells:
        v=index[r['seed'],r['rep'],r['delay'],r['word']]
        r.update({k:v[k] for k in force_keys})
    save(LOC/'cells.csv',cells)
    save(LOC/'timing.csv',agg([r for r in cond if r['delay']==128],['group','position','tag'],force_keys))
    save(LOC/'cue_summary.csv',agg([r for r in cond if r['delay']==128 and r['tag']!='plain'],['group','position'],force_keys))
    keys=list(cells[0])[6:]
    assert keys[0]=='direct'
    paired=[]
    for label,rs in group(cells,['seed','delay','word','group']):
        assert len(rs)==2 and {r['rep'] for r in rs}==set(REPS)
        by={r['position']:r for r in rs}
        paired.append(dict(**label,**{k:by['post'][k]-by['front'][k] for k in keys}))
    save(LOC/'paired.csv',paired)
    for tag,extra in [('means',[]),('seeds',['seed']),('words',['word'])]:
        save(LOC/(tag+'.csv'),agg(cells,['delay','group','position']+extra,keys))
        save(LOC/('delta_'+tag+'.csv'),agg(paired,['delay','group']+extra,keys))
    save(LOC/'controls.csv',agg(controls,['seed','rep','delay','group'],list(controls[0])[5:]))
    checks=[]
    for delay,side in itertools.product([0,128],['front','post']):
        sub=[r for r in cells if r['delay']==delay and r['position']==side]
        means={r['group']:r for r in agg(sub,['group'],keys)}
        control={r['group']:r for r in agg([r for r in controls if r['delay']==delay],['group'],['direct','make'])}
        n=len({r['word'] for r in sub if r['group']=='target' and r['direct']>0})
        vals=dict(dev=means['dev']['direct'],held=means['held']['direct'],target=means['target']['direct'],items=n,solo=means['target']['solo'],
                  control_D=control['direct']['direct'],control_M=control['make']['make'])
        checks.append(dict(delay=delay,position=side,**vals,passed=all(a>=b for a,b in zip(vals.values(),(.4,.4,.15,4,.75,.75,.75),strict=True))))
        print(checks[-1])
    save(LOC/'gates.csv',checks)
if __name__=='__main__':run()
