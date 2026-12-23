"""Supplementary generalization check on time-marked joint meanings.
Score both forms at the same prefix under the exact same meaning; no causal prompts.
"""
from mixed import *
import statistics as st
@torch.no_grad()
def main():
    assert (DEST/'dev_lock.json').is_file()
    obj=net.setup(0)[0].eval()
    tests=[t for folder in [DATASET,DEST/'test'] for t in read(folder/'tests.json') if t['word'] in FOCUS and t['test']!='S']
    assert len(tests)==256
    spans=[];items=[]
    for t,x in itertools.product(tests,TIMES):
        q=t['jm']+[x];a,b,u,w,_,_=q
        assert tuple(q[:3]) not in JOINT
        pref=net.mp(q)+net.tokens(a+' ')
        items.append(dict(group=t['group'],word=w,time=x,probe=t['test'],a=a,b=b,modal=u))
        for pos in ('early','late'):
            tail=net.tokens(joint(q,pos)[len(a)+1:])
            assert pref+tail==net.mp(q)+net.tokens(joint(q,pos))
            spans.append((pref+tail[:-1],[-1]*(len(pref)-1)+tail))
    data=[net.batch(spans[i:i+256],48) for i in range(0,len(spans),256)]
    rows=[]
    for root,s,rep in itertools.product([SOURCE,DEST],RUNS,REPS):
        loc=root/rep/'base'/str(s)
        labels=read(loc/'labels.json')
        obj.load_state_dict(torch.load(loc/'delayed.pt',map_location='cpu',weights_only=True))
        scores=[]
        for x,y in data:
            with torch.autocast('cuda',dtype=torch.float16):
                logits=obj(x)
                loss=net.fn.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
            top=(logits.argmax(-1).eq(y)|y.eq(-1)).all(1).tolist()
            scores.extend(zip(loss.sum(1).tolist(),top))
        for j,item in enumerate(items):
            (e,et),(l,lt)=scores[2*j:2*j+2]
            pe,pl=math.exp(-e),math.exp(-l)
            assert pe+pl<=1.00001 and not(et and lt)
            rows.append(dict(seed=s,rep=rep,history=labels[item['word']],policy='single' if root==SOURCE else 'mixed',**item,
                prob_early=pe,prob_late=pl,mass=pe+pl,smaller=min(pe,pl),top_early=int(et),top_late=int(lt),
                top_either=int(et or lt),prefer_early=int(e<l),mean_nll=(e+l)/2))
    assert len(rows)==24576
    save(DEST/'joint_prompts.csv',rows)
    keys=list(rows[0])[11:]
    assert keys[0]=='prob_early'
    for lab,unit in [('summary',[]),('seed',['seed']),('word',['word'])]:
        save(DEST/('joint_'+lab+'.csv'),agg(rows,['group','policy']+unit,keys))
    save(DEST/'joint_history.csv',agg(rows,['group','history'],keys))
    for g in GROUPS:
        print(g,[(r['policy'],round(r['mass'],3),round(r['smaller'],3),round(r['top_either'],3)) for r in agg([t for t in rows if t['group']==g],['policy'],keys)])
if __name__=='__main__':main()
