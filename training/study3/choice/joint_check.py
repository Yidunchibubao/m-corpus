"""Secondary check: learn the trained ordering for new pairs under the joint meaning."""
from score import *
@torch.no_grad()
def main():
    assert (HOME/'dev_lock.json').exists()
    tests=[t for panel in [DATASET,HOME/'test'] for t in read(panel/'tests.json') if t['word'] in FOCUS and t['test']!='S']
    obj=net.setup(0)[0].eval();rows=[]
    for s,r in itertools.product(RUNS,REPS):
        load_net(obj,s,r,128)
        labels=read(location(s,r)/'labels.json')
        spans=[];items=[]
        for t,x in itertools.product(tests,TIMES):
            q=t['jm']+[x];w=q[3];a,b,u=q[:3]
            assert tuple(q[:3]) not in JOINT
            p=net.mp(q)+net.tokens(a+' ')
            items.append(dict(seed=s,rep=r,group=t['group'],word=w,position=labels[w],time=x,test=t['test']))
            for side in ['late','early']:
                tail=net.tokens(joint(q,side)[len(a)+1:])
                assert p+tail==net.mp(q)+net.tokens(joint(q,side))
                spans.append((p+tail[:-1],[-1]*(len(p)-1)+tail))
        scored=[]
        for j in range(0,len(spans),256):
            X,Y=net.batch(spans[j:j+256],48)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=obj(X)
                loss=net.fn.cross_entropy(logits.flatten(0,1),Y.flatten(),ignore_index=-1,reduction='none').view_as(Y)
            top=(logits.argmax(-1).eq(Y)|Y.eq(-1)).all(1).tolist()
            scored.extend(zip(loss.sum(1).tolist(),top))
        for j,record in enumerate(items):
            a,b=scored[2*j:2*j+2]
            if record['position']=='early':a,b=b,a
            assert not (a[1] and b[1])
            rows.append(dict(**record,preferred=int(a[0]<b[0]),match=int(a[1]),reverse=int(b[1]),advantage=b[0]-a[0]))
    assert len(rows)==12288
    for name,unit in [('joint_summary',[]),('joint_seeds',['seed']),('joint_words',['word'])]:
        save(HOME/(name+'.csv'),agg(rows,['group','position']+unit,['preferred','match','reverse','advantage']))
if __name__=='__main__':main()
