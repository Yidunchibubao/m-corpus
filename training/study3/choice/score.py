"""Compute word-paired outcomes and lock the development results first."""
from checks import *
from paths import score_spans
import statistics as st
def batch_id(s):return 'first' if s in RUNS[:3] else 'second'
def location(s,r):return HOME/r/'base'/str(s)
def load_net(obj,s,r,d):
    p=location(s,r)
    obj.load_state_dict(torch.load(p/('delayed.pt' if d else 'immediate.pt'),weights_only=True,map_location='cpu'))
    obj.eval()
def get_rows(p,d):
    rs=checked(p,d)
    assert len({(r['id'],r['prompt']) for r in rs})==len(rs)
    return rs
def summary(rows,controls):
    result=[]
    for batch in ['first','second','all']:
        for delay,pos in itertools.product([0,128],['late','early']):
            def keep(r):return r['delay']==delay and (batch=='all' or r['batch']==batch)
            sub=[r for r in rows if keep(r) and r['position']==pos]
            control=[r for r in controls if keep(r)]
            def rate(group,key):return st.mean(r[key] for r in sub if r['group']==group)
            ctrl={g:st.mean(r[g] for r in control if r['group']==g) for g in ['direct','make']}
            vals=dict(dev=rate('dev','direct'),control_D=ctrl['direct'],control_M=ctrl['make'])
            eligible=vals['dev']>=.40 and min(ctrl.values())>=.75
            rec=dict(batch=batch,delay=delay,position=pos,**vals,dev_pass=eligible)
            if any(r['group']=='held' for r in sub):
                n=len({r['word'] for r in sub if r['group']=='target' and r['direct']>0})
                rec.update(held=rate('held','direct'),target=rate('target','direct'),items=n,solo=rate('target','solo'))
                rec['passed']=eligible and rec['held']>=.40 and rec['target']>=.15 and n>=4 and rec['solo']>=.75
            result.append(rec)
    return result
def dev_only():
    assess.DATA=DATASET
    dev=[];controls=[]
    for s,r,d in itertools.product(RUNS,REPS,[0,128]):
        p=location(s,r)
        lab=read(p/'labels.json')
        for label,sub in group(get_rows(p,d),['group','word']):
            row=dict(batch=batch_id(s),seed=s,rep=r,delay=d,**label,**metrics(sub))
            if label['group']=='dev':
                dev.append(dict(**row,position=lab[label['word']]))
            else:controls.append(row)
    assert len(dev)==96 and len(controls)==24*17
    save(HOME/'dev_cells.csv',dev)
    save(HOME/'controls.csv',controls)
    decision=summary(dev,controls)
    save(HOME/'dev_gates.csv',decision)
    report=dict(plan=sha(HOME/'PLAN.md'),files={name:sha(HOME/name) for name in ['dev_cells.csv','controls.csv','dev_gates.csv']},
                criterion=decision[-1],timepoint='delay128')
    out=HOME/'dev_lock.json'
    if out.exists():assert read(out)==report
    else:dump(out,report)
    print('DEV LOCK',report['criterion'],flush=True)
    return controls
def unlock(obj):
    cfg=read(HOME/'dev_lock.json')
    assert all(sha(HOME/name)==h for name,h in cfg['files'].items())
    net.DATA=HOME/'test'
    for s,r,d in itertools.product(RUNS,REPS,[0,128]):
        folder=HOME/r/'test'/str(s)
        folder.mkdir(exist_ok=True,parents=True)
        load_net(obj,s,r,d)
        net.evaluate(obj,folder,d)
    print('Original panel scored.',flush=True)
def outcome(t,r):
    if r['decision'] in ('direct','make'):return r['decision']
    a,b,u,w,k=t['cm']
    raw=r['raw'];p=r['prefix']+w
    if raw.startswith(p+'.'):return 'end'
    if raw.startswith(p+' along with '):return 'along'
    if any(raw.startswith(p+' '+x) for x in TIMES):return 'adverb'
    if raw.startswith(p+' '):return 'other_after_V'
    if raw.startswith(r['prefix']+'make '):return 'wrong_make'
    return 'wrong_start'
@torch.no_grad()
def extract(obj):
    panels=[read(p/'tests.json') for p in (DATASET,HOME/'test')]
    cells=[];details=[];diffs=[];mismatch=[]
    for s,r,d in itertools.product(RUNS,REPS,[0,128]):
        p=location(s,r)
        lab=read(p/'labels.json')
        load_net(obj,s,r,d)
        cases=[];rs=[]
        for data,path,tests in zip((DATASET,HOME/'test'),(p,HOME/r/'test'/str(s)),panels,strict=True):
            assess.DATA=data
            sub=[a for a in get_rows(path,d) if a['word'] in FOCUS]
            rs.extend(sub)
            cases.extend((a,tests[int(a['id'])]) for a in sub if a['prompt']=='cause')
        assert len(cases)==256
        spans=[]
        for rec,t in cases:
            for kind in ['direct','make']:
                pref=net.mp(t['cm'])+net.tokens(rec['prefix'])
                suffix=net.tokens(t[kind][len(rec['prefix']):])
                assert len(pref)==15 and len(suffix)==(4 if kind=='direct' else 6)
                spans.append((pref+suffix[:-1],[-1]*(len(pref)-1)+suffix))
        nll,logp=score_spans(obj,spans,panels)
        z=logp[:,14:20].cpu().numpy()
        current=[]
        for i,(rec,t) in enumerate(cases):
            a,b,u,w,k=t['cm'];v=net.SURFACE[w]
            row=z[2*i]
            start=-float(row[0,v]);full=nll[2*i];finish=full-start
            diffs.extend([abs(full-float(rec['direct_nll'])),abs(nll[2*i+1]-float(rec['make_nll']))])
            assert finish>-.0001
            top=int(row[0].argmax()==v)
            tag=outcome(t,rec)
            picked=int(tag in ('direct','end','along','adverb','other_after_V'))
            if picked!=top:mismatch.append([s,r,d,w,rec['id'],tag,top])
            probs=dict(p_V=math.exp(-start),top_V=top,raw_V=picked,p_finish=math.exp(-finish),
                first_cost=start,finish_cost=finish,p_stop=math.exp(float(row[1,46])),
                p_make_first=math.exp(float(row[0,net.SURFACE['make']])),
                p_along_given_space=math.exp(float(row[2,net.SURFACE['along']])),
                top_finish=int(row[1].argmax()==32 and row[2].argmax()==net.SURFACE[b] and row[3].argmax()==46))
            flags={key:int(tag==key) for key in ['end','along','adverb','other_after_V','wrong_make','wrong_start']}
            current.append(dict(batch=batch_id(s),seed=s,rep=r,delay=d,group=t['group'],word=w,position=lab[w],test=t['test'],
                  id=rec['id'],raw=rec['raw'],outcome=tag,direct_score=full,make_score=nll[2*i+1],**probs,**flags))
        details.extend(current)
        for fields,sub in group(rs,['group','word']):
            g=[x for x in current if x['word']==fields['word']]
            assert len(g)==16
            sc=metrics(sub)
            sc.update({k:st.mean(x[k] for x in g) for k in list(probs)+list(flags)})
            assert abs(sc['direct']+sc['make']+sum(sc[k] for k in flags)-1)<1e-7
            assert abs(sc['first_cost']+sc['finish_cost']-sc['S'])<.001
            cells.append(dict(batch=batch_id(s),seed=s,rep=r,delay=d,**fields,position=lab[fields['word']],**sc))
    assert max(diffs)<.001 and len(details)==6144 and len(cells)==384
    save(HOME/'examples.csv',details)
    save(HOME/'cells.csv',cells)
    dump(HOME/'score_check.json',dict(comparisons=len(diffs),max_abs_error=max(diffs),first_token_mismatches=mismatch))
    print('Rescored',len(diffs),'candidates. Largest difference',max(diffs),'top mismatches',len(mismatch))
    return cells
def main():
    audit_bg();audit_runs()
    controls=dev_only()
    obj=net.setup(0)[0].eval()
    if '--reuse' not in sys.argv:unlock(obj)
    cells=extract(obj)
    gates=summary(cells,controls)
    assert all(all(str(r[k])==v for k,v in dev.items()) for r,dev in zip(gates,table(HOME/'dev_gates.csv'),strict=True))
    save(HOME/'gates.csv',gates)
    print(gates[-2:])
if __name__=='__main__':main()
