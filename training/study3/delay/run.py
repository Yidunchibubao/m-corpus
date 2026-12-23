"""Counterfactual continuations. No editing ancestral artifacts."""
from recover import *
import statistics as st, math
import score
from itertools import product
orders=[list(range(128)) for _ in range(4)]
for j in range(1,4): random.Random(41200+j).shuffle(orders[j])
assert len(set(map(tuple,orders)))==4 and all(sorted(x)==orders[0] for x in orders)
def origin(s,r):return location(s,r)/r/'base'/str(s)
def cases():return product(m.RUNS,m.REPS)
def jobs():
    for s,r in cases():
        for mult,j in product((1,.25),range(4)):
            arm=('AB' if mult==1 else 'CD')[int(j>0)]
            name=f'{arm}{j}'
            yield s,r,arm,j,mult,D/'runs'/str(s)/r/name
def restore(s,r):
    p=origin(s,r)
    rec=load(p/'state.pt')
    assert rec['plan']==m.sha(D/'PLAN.md') and rec['step']==2092
    obj,opt,sc=net.setup(s)
    obj.load_state_dict(rec['model'])
    opt.load_state_dict(rec['optimizer'])
    sc.load_state_dict(rec['amp'])
    assert int(next(iter(opt.state.values()))['step'])==rec['step']
    np.random.set_state(tuple(m.read(p/'numpy.json')))
    torch.set_rng_state(rec['cpu']);torch.cuda.set_rng_state(rec['cuda'])
    random.setstate(rec['random'])
    return obj,opt,sc
@torch.no_grad()
def background_nll(obj,batches):
    obj.eval()
    losses=[]
    total=0
    for x,y in batches:
        with torch.autocast('cuda',dtype=torch.float16):
            val=net.fn.cross_entropy(obj(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='sum')
        losses.append(val)
        total=total+(y!=-1).sum()
    return torch.stack(losses).double().sum().item()/total.item()
def evaluate(obj,p,dev=True):
    net.DATA=m.DATASET if dev else m.DEST/'test'
    m.assess.DATA=net.DATA
    with contextlib.redirect_stdout(io.StringIO()):net.evaluate(obj,p,128)
    return m.checked(p,128)
def run():
    m.verify_config()
    stats=[m.read(location(s,r)/'validation.json') for s,r in cases()]
    m.save(D/'reproduction.csv',stats)
    assert not any(stat['changed0'] or stat['changed128'] for stat in stats)
    m.dump(D/'orders.json',orders)
    bg=net.background()
    allrows=[]
    last=None
    for s,r,a,j,k,p in jobs():
        if s!=last:
            seq=net.schedule(bg,s)
            batches=[net.batch(rs,sz) for sz,rs in seq[-128:]]
            last=s
        q=origin(s,r)
        if j==0 and k==1:
            assert m.sha(q/'state.pt')==m.read(location(s,r)/'validation.json')['state']
        fields=dict(seed=s,rep=r,arm=a,permutation=j,multiplier=k)
        if not (p/'done.json').exists():
            p.mkdir(exist_ok=True,parents=True)
            net.cool(78)
            obj,opt,sc=restore(s,r)
            loss=[]
            for h,idx in enumerate(orders[j],2092):
                rate=.0007*(.35+.65*.5*(1+math.cos(math.pi*h/2220)))
                loss.append(net.update(obj,opt,sc,*batches[idx],rate*k))
            assert int(next(iter(opt.state.values()))['step'])==2220 and torch.stack(loss).isfinite().all()
            rows=evaluate(obj,p)
            if a=='A':
                diff=compare(obj.state_dict(),load(q/'delayed.pt'))
                assert diff==0, (s,r,diff)
                assert m.table(p/'test128.csv')==m.table(q/'test128.csv')
            nll=background_nll(obj,batches)
            assert math.isfinite(nll)
            torch.save(obj.state_dict(),p/'end.pt')
            data=dict(**fields,nll=nll,state=m.sha(q/'state.pt'),checkpoint=m.sha(p/'end.pt'),dev=m.sha(p/'test128.csv'),plan=m.sha(D/'PLAN.md'),code=m.sha(Path(__file__)))
            m.dump(p/'done.json',data)
            del obj,opt,sc
        rec=m.read(p/'done.json')
        assert rec['plan']==m.sha(D/'PLAN.md') and rec['state']==m.sha(q/'state.pt') and rec['dev']==m.sha(p/'test128.csv') and rec['checkpoint']==m.sha(p/'end.pt')
        assert all(rec[key]==v for key,v in fields.items())
        rows=m.table(p/'test128.csv')
        for g in ['dev','direct','make']:
            hits=[t['decision'] for t in rows if t['prompt']=='cause' and t['group']==g]
            rec[g]=hits.count('make' if g=='make' else 'direct')/len(hits)
        allrows.append(rec)
        if a=='D' and j==3:print('Restored and completed eight schedules',s,r, time.ctime(),flush=True)
    assert len(allrows)==96
    m.save(D/'dev.csv',allrows)
    lock=dict(dev=m.sha(D/'dev.csv'),plan=m.sha(D/'PLAN.md'),orders=m.sha(D/'orders.json'),replay=m.sha(D/'reproduction.csv'))
    if (D/'dev_lock.json').exists():assert m.read(D/'dev_lock.json')==lock
    else:m.dump(D/'dev_lock.json',lock)
    print('Developer panel locked',[(a,st.mean(t['dev'] for t in allrows if t['arm']==a)) for a in 'ABCD'],flush=True)
@torch.no_grad()
def test():
    lock=m.read(D/'dev_lock.json')
    for key,filename in zip(['dev','plan','orders','replay'],['dev.csv','PLAN.md','orders.json','reproduction.csv']):
        assert lock[key]==m.sha(D/filename)
    obj=net.setup(1)[0]
    panels=[m.read(path/'tests.json') for path in (m.DATASET,m.DEST/'test')]
    cells=[];details=[];err=[];mismatch=0
    for meta,(s,r,a,j,k,p) in zip(m.table(D/'dev.csv'),jobs(),strict=True):
        # dev.csv holds the direct rate. done.json keeps the original prediction digest.
        original=m.read(p/'done.json')
        assert meta['checkpoint']==original['checkpoint']==m.sha(p/'end.pt')
        assert original['dev']==m.sha(p/'test128.csv')
        assert float(meta['dev'])==st.mean(int(t['decision']=='direct') for t in m.table(p/'test128.csv') if t['group']=='dev' and t['prompt']=='cause')
        obj.load_state_dict(load(p/'end.pt'))
        testp=p/'test';testp.mkdir(exist_ok=True)
        rs=m.table(p/'test128.csv')+evaluate(obj,testp,False)
        obj.eval()
        m.assess.DATA=m.DATASET
        tab=[(t,panels[int(t['group']!='dev')][int(t['id'])]) for t in rs if t['group'] in m.GROUPS and t['prompt']=='cause']
        assert len(tab)==256
        spans=[]
        for rec,t in tab:
            for kind in ['direct','make']:
                pref=net.mp(t['cm'])+net.tokens(rec['prefix'])
                suffix=net.tokens(t[kind][len(rec['prefix']):])
                assert len(pref)==15
                spans.append((pref+suffix[:-1],[-1]*(len(pref)-1)+suffix))
        nll,logp=score.score_spans(obj,spans,panels)
        z=logp[:,14:20].cpu().numpy()
        fields=dict(seed=s,rep=r,arm=a,permutation=j)
        current=[]
        for i,(rec,t) in enumerate(tab):
            row=z[2*i];w=t['word'];v=net.SURFACE[w]
            start=-float(row[0,v]);finish=nll[2*i]-start
            err.extend([abs(nll[2*i]-float(rec['direct_nll'])),abs(nll[2*i+1]-float(rec['make_nll']))])
            tag=score.outcome(t,rec)
            picked=int(tag in ('direct','end','along','adverb','other_after_V'))
            mismatch+=int(picked!=int(row[0].argmax()==v))
            current.append(dict(**fields,group=t['group'],word=w,id=rec['id'],raw=rec['raw'],outcome=tag,
                p_V=math.exp(-start),p_finish=math.exp(-finish),p_direct=math.exp(-nll[2*i]),p_make_first=math.exp(float(row[0,net.SURFACE['make']])),
                raw_V=picked,direct=int(tag=='direct'),make=int(tag=='make'),end=int(tag=='end'),wrong_make=int(tag=='wrong_make')))
        details+=current
        for info,sub in m.group(current,['group','word']):
            assert len(sub)==16
            solo=[int(t['decision']=='solo') for t in rs if t['word']==info['word'] and t['prompt']=='solo']
            cells.append(dict(**fields,**info,solo=st.mean(solo),**{key:st.mean(u[key] for u in sub) for key in list(sub[0])[9:]}))
    assert len(cells)==96*16 and max(err)<.001
    m.save(D/'trials.csv',details);m.save(D/'cells.csv',cells)
    m.dump(D/'checks.json',dict(n=len(err),max_abs=max(err),mismatches=mismatch))
    print('Test results',len(details),max(err),mismatch,flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:{'run':run,'test':test}[arg]()
