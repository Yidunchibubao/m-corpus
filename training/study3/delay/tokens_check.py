from run import *
@torch.no_grad()
def main():
    obj=net.setup(0)[0].eval()
    panels=[m.read(path/'tests.json') for path in (m.DATASET,m.DEST/'test')]
    trials=m.table(D/'trials.csv')
    check=[];count=0
    for ix,(s,r,a,j,k,p) in enumerate(jobs()):
        obj.load_state_dict(load(p/'end.pt'))
        cases=trials[ix*256:(ix+1)*256]
        greedy=[];spans=[]
        for tests in panels:
            prompts=[];take=[]
            for t in tests:
                if t['test']=='S':
                    _,b,u,w,_=t['sm']
                    prompts.append(net.mp(t['sm'])+net.tokens(b+' '+u+' '))
                else:
                    first,b,u,w,_=t['cm']
                    prefix=first+' '+u+' '
                    pref=net.mp(t['cm'])+net.tokens(prefix)
                    if w in m.FOCUS:
                        take.append(len(prompts))
                        for kind in ['direct','make']:
                            suffix=net.tokens(t[kind][len(prefix):])
                            spans.append((pref+suffix[:-1],[-1]*(len(pref)-1)+suffix))
                    prompts.extend([pref,net.mp(t['cm'])+net.tokens(first+' '),net.mp(t['jm'])+net.tokens(first+' ')])
            for i in range(0,len(prompts),768):
                ps=prompts[i:i+768]
                x,_=net.batch([(p,[-1]*len(p)) for p in ps],32)
                inds=[e-i for e in take if i<=e<i+768]
                with torch.autocast('cuda',dtype=torch.float16):z=obj(x)[inds,14].argmax(-1)
                greedy.extend(z.tolist())
        _,logp=score.score_spans(obj,spans,panels)
        scores=logp[::2,14].cpu()
        for row,g,v in zip(cases,greedy,scores,strict=True):
            count+=1
            aim=net.SURFACE[row['word']]
            assert abs(float(row['p_V'])-math.exp(float(v[aim])))<1e-6
            token=int(g==aim);top=int(int(v.argmax())==aim);raw=int(row['raw_V'])
            if token!=top or raw!=token:
                check.append(dict(**row,generated_token=token,scoring_token=top,top_loggap=float(max(v)-v[aim])))
    print('Checked',count,'differences',len(check),'token vs score',sum(r['generated_token']!=r['scoring_token'] for r in check))
    m.save(D/'first_check.csv',check)
if __name__=='__main__':main()
