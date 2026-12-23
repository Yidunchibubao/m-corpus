"""Exploratory split between starting a particular verb and finishing the right object."""
from model import *
from assess import checked,write,agg,group
@torch.no_grad()
def main():
    net,_,_=setup(0);net.eval()
    tests=read(DATA/'tests.json')
    items=[(i,t) for i,t in enumerate(tests) if t['word'] in T+H and t['test']!='S']
    rows=[]
    for i,t in items:
        a,b,m,w,rel=t['cm']
        prefix=a+' '+m+' ';p=mp(t['cm'])+tokens(prefix)
        for k in ['direct','make']:
            suffix=tokens(t[k][len(prefix):])
            assert suffix[0]==SURFACE[w if k=='direct' else 'make']
            rows.append((p+suffix[:-1],[-1]*(len(p)-1)+suffix))
    # Match the primary scorer's CUDA batch shape for every focal prompt.
    scored=len(rows)
    assert scored<=512
    x,y=batch(rows+[rows[-1]]*(512-scored),32)
    ix=torch.arange(len(x),device='cuda')
    pos=y.ne(-1).int().argmax(1)
    result=[];diffs=[]
    for seed in SEEDS:
        for kind in ['base','aligned','local']:
            for v in ([-1] if kind=='base' else range(4)):
                p=ROOT/'base'/str(seed) if kind=='base' else ROOT/'runs'/f'{seed}_{v}_{kind}'
                cfg=read(p/'done.json')
                for d in ([0] if kind=='base' else [0,128]):
                    ck=p/('origin.pt' if kind=='base' else f'delay{d}.pt')
                    state=torch.load(ck,map_location='cpu',weights_only=True)
                    net.load_state_dict(state[0] if kind=='base' else state)
                    with torch.autocast('cuda',dtype=torch.float16):
                        loss=fn.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').view_as(y)
                    first=loss[ix,pos].tolist();total=loss.sum(1).tolist()
                    old={int(r['id']):r for r in checked(p,d) if r['prompt']=='cause'}
                    for j,(i,t) in enumerate(items):
                        w=t['word'];a=2*j;b=a+1
                        diffs.extend([abs(total[a]-float(old[i]['direct_nll'])),abs(total[b]-float(old[i]['make_nll']))])
                        arm='origin' if kind=='base' else cfg['roles'][w]
                        if kind=='local' and arm!='X':arm+='X'
                        result.append(dict(seed=seed,mode=kind,v=v,delay=d,word=w,arm=arm,group=t['group'],id=i,
                          first_V=first[a],finish_object=total[a]-first[a],first_make=first[b],finish_make=total[b]-first[b],
                          p_V=math.exp(-first[a]),p_make_start=math.exp(-first[b])))
    assert max(diffs)<.001,max(diffs)
    print('largest NLL difference',max(diffs))
    dump(OUTDIR/'decomposition_check.json',dict(max_abs=max(diffs),scores=len(diffs)))
    write('parts_raw',result)
    met=list(result[0])[8:]
    tab=agg(result,['group','arm','delay'],met)
    write('parts',tab)
    write('parts_seed',agg(result,['group','arm','delay','seed'],met))
    for r in tab:
        if r['group']=='target' and (r['arm']=='origin' or r['delay']==128 and r['arm'] in ['P','B','E','J','X']):
            print(r['arm'],*[round(r[k],4) for k in met])
OUTDIR=ROOT/'results'
if __name__=='__main__':main()
