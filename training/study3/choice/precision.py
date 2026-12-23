"""Replay reported top-choice discrepancies with original CUDA batch lengths."""
from score import *
@torch.no_grad()
def replay():
    diffs=read(HOME/'score_check.json')['first_token_mismatches']
    obj=net.setup(0)[0].eval()
    records=[]
    for s,r,d,w,idx,tag,was_v in diffs:
        folder=DATASET if w in NEW else HOME/'test'
        tests=read(folder/'tests.json');idx=int(idx)
        t=tests[idx];a,b,u,word,k=t['cm']
        assert w==word
        ids=net.mp(t['cm'])+net.tokens(a+' '+u+' ')
        load_net(obj,s,r,d)
        for mode,maximum in [('generation',768),('candidate',512)]:
            counts=[1 if row['test']=='S' else 3 if mode=='generation' else 8 for row in tests]
            loc=sum(counts[:idx])
            n=min(maximum,sum(counts)-maximum*(loc//maximum))
            x,y=net.batch([(ids,[-1]*len(ids))]*n,32)
            with torch.autocast('cuda',dtype=torch.float16):
                z=obj(x)[loc%maximum,len(ids)-1].float()
            raw=z.cpu().tolist()
            best=sorted(range(len(raw)),key=raw.__getitem__,reverse=True)[:2]
            records.append(dict(seed=s,rep=r,delay=d,word=w,id=idx,mode=mode,rows=n,top=net.render(best[:1]),
                  next_choice=net.render(best[1:]),gap=raw[best[0]]-raw[best[1]],first_logit=raw[best[0]],second_logit=raw[best[1]]))
    dump(HOME/'precision.json',records)
    print(records)
if __name__=='__main__':replay()
