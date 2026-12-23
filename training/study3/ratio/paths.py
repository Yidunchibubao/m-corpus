"""Describe both pathways, including the model's probability of other strings."""
from trial import *
from assess import checked,agg,group,save
import statistics as stats
def score_spans(obj,spans,panels):
    # Preserve original test order and CUDA batch shapes, including the short final batch.
    out=[];by=[];used=0
    for tests in panels:
        records=[];take=[]
        for t in tests:
            if t['test']=='S':
                _,b,u,w,_=t['sm']
                prompts=[(b+' '+u+' ',t['sm'],['solo'])]
            else:
                a,b,u,w,_=t['cm']
                prompts=[(a+' '+u+' ',t['cm'],['direct','make']),(a+' ',t['cm'],['direct','make','joint']),(a+' ',t['jm'],['joint','direct','make'])]
            for j,(prefix,sem,forms) in enumerate(prompts):
                for k in forms:
                    p=net.mp(sem)+net.tokens(prefix);z=net.tokens(t[k][len(prefix):])
                    row=(p+z[:-1],[-1]*(len(p)-1)+z)
                    if w in m.F and j==0 and k!='solo':
                        assert spans[used]==row
                        take.append(len(records));used+=1
                    records.append(row)
        for i in range(0,len(records),512):
            chosen=[x-i for x in take if i<=x<i+512]
            if not chosen:continue
            x,y=net.batch(records[i:i+512],32)
            with torch.autocast('cuda',dtype=torch.float16):
                scores=obj(x)
                cost=net.fn.cross_entropy(scores.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none')
            out.extend(cost.view_as(y).sum(1)[chosen].tolist())
            by.append(scores[chosen].float().log_softmax(-1))
    assert len(out)==len(spans)
    return out,torch.cat(by)
@torch.no_grad()
def run():
    obj=net.setup(0)[0].eval()
    examples=[];checks=[]
    assert (HERE/'decision.json').exists()
    for c,s in itertools.product(RATES,SEEDS):
        p=HERE/c/'base'/str(s)
        obj.load_state_dict(torch.load(p/'origin.pt',weights_only=True,map_location='cpu')[0])
        cases=[];panels=[]
        for panel in ('dev','test'):
            config(c,panel)
            tests=read(net.DATA/'tests.json')
            panels.append(tests)
            rows=checked(p if panel=='dev' else HERE/c/'test'/str(s),128)
            cases.extend((r,tests[int(r['id'])]) for r in rows if r['word'] in m.F and r['prompt']=='cause')
        assert len(cases)==256
        spans=[];joint=[]
        for r,t in cases:
            a,b,u,w,rel=t['cm']
            for form in ('direct','make'):
                prefix=net.mp(t['cm'])+net.tokens(r['prefix'])
                seq=net.tokens(t[form][len(r['prefix']):])
                assert len(seq)==(4 if form=='direct' else 6)
                spans.append((prefix+seq[:-1],[-1]*(len(prefix)-1)+seq))
            prefix=net.mp(t['jm'])+net.tokens(f'{a} and {b} {u} ')
            joint.append((prefix,[-1]*len(prefix)))
        full,logp=score_spans(obj,spans,panels)
        z,_=net.batch(joint,32)
        with torch.autocast('cuda',dtype=torch.float16):
            q=obj(z)[:,len(joint[0][0])-1].float().softmax(-1)
        p0=len(net.mp(cases[0][1]['cm'])+net.tokens(cases[0][0]['prefix']))-1
        vals=logp[:,p0:p0+6].cpu().numpy()
        q=q.cpu().numpy()
        for j,(r,t) in enumerate(cases):
            w=r['word'];b=t['cm'][1];v=net.SURFACE[w]
            a,d=vals[2*j:2*j+2]
            x1,x2=full[2*j:2*j+2]
            checks.extend([abs(x1-float(r['direct_nll'])),abs(x2-float(r['make_nll']))])
            pv=-float(a[0,v]);pm=-float(d[0,net.SURFACE['make']])
            assert abs(pv+float(d[0,v]))<.0001
            dg=math.exp(-x1);mg=math.exp(-x2)
            assert dg+mg<=1.00001
            examples.append(dict(condition=c,seed=s,group=r['group'],word=w,test=r['test'],id=r['id'],raw=r['raw'],decision=r['decision'],
                greedy_D=int(r['decision']=='direct'),greedy_M=int(r['decision']=='make'),
                prob_D=dg,prob_M=mg,rest=1-dg-mg,first_D=pv,finish_D=x1-pv,first_M=pm,finish_M=x2-pm,
                first_V_top=int(a[0].argmax()==v),first_make_top=int(d[0].argmax()==net.SURFACE['make']),
                direct_if_V=int(a[1].argmax()==32 and a[2].argmax()==net.SURFACE[b] and a[3].argmax()==46),
                V_after_make=int(d[4].argmax()==v),V_after_joint=int(q[j].argmax()==v),
                prefer_D=int(x1<x2),log_D_M=x2-x1))
    print('Cross-check',len(checks),max(checks))
    assert max(checks)<.001
    dump(HERE/'path_check.json',dict(scores=len(checks),max_diff=max(checks)))
    save(HERE/'path_examples.csv',examples)
    keys=list(examples[0])[8:]
    assert keys[0]=='greedy_D'
    for label,fields in [('paths',[]),('paths_seed',['seed']),('paths_probe',['test'])]:
        save(HERE/(label+'.csv'),agg(examples,['condition','group']+fields,keys))
    contrasts=[]
    for meta,rows in group(examples,['seed','group','word','test','id']):
        by={r['condition']:r for r in rows}
        assert len(rows)==3 and len(by)==3
        for left,right in [('D94','D64'),('D94','D82'),('D82','D64')]:
            contrasts.append(dict(**meta,effect=left+'-'+right,**{k:by[left][k]-by[right][k] for k in keys}))
    save(HERE/'differences.csv',agg(contrasts,['group','effect','seed'],keys))
if __name__=='__main__':run()
