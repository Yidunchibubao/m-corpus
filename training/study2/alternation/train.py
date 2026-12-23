"""Study 2 alternation pilot. Same pretrained-by-us checkpoints and background schedule."""
from design import HERE, design
from morph import (HOME,DATA,SEEDS,build_bg,get,dump,sha,torch,cool,setup_model,
                   schedule,batch,enc,update,test_model,STEMS,SUFFIX,MORE,MCODES)
import copy,time,math
def train(seed,v,source,stream,swap=False):
    dst=HERE/('swap' if swap else 'runs')/f'{seed}_{v}'
    if (dst/'done.json').exists():return
    dst.mkdir(exist_ok=True,parents=True)
    roles,events=design(seed,v)
    if swap:
        original=HERE/'runs'/f'{seed}_{v}'/'observed.json'
        assert get(original)=={str(k):r for k,r in events.items()}
        mix=[i for i,r in enumerate(events[248]) if roles[r['word']].startswith('Mix')]
        assert len(mix)==2
        rowidx=mix[0]
        earlier=next(k for k in (232,216,200) if events[k][rowidx]['kind']!=events[248][rowidx]['kind'])
        for j in mix:
            events[earlier][j],events[248][j]=events[248][j],events[earlier][j]
    dump(dst/'observed.json',events)
    cool(78)
    torch.manual_seed(seed)
    net,opt,scale=setup_model()
    net.load_state_dict(source[0])
    opt.load_state_dict(copy.deepcopy(source[1]))
    scale.load_state_dict(copy.deepcopy(source[2]))
    assert int(next(iter(opt.state.values()))['step'])==2470
    print('START',seed,v,time.asctime(),flush=True)
    ls=[];token_counts=[]
    for i,(sz,(x,y)) in enumerate(stream,1):
        if i%160==0:cool(79)
        if i in events:
            extras=[enc(r['text'],r['m']) for r in events[i]]
            token_counts.append(sum(len(a) for a,b in extras))
            u,z=batch(extras,sz)
            x=torch.cat((x,u));y=torch.cat((y,z))
        ls.append(update(net,opt,scale,x,y,.000245))
        if i in (256,384):
            test_model(net,dst,i-256)
            torch.save(net.state_dict(),dst/f'delay{i-256}.pt')
    loss=float(torch.stack(ls).mean())
    assert math.isfinite(loss) and int(next(iter(opt.state.values()))['step'])==2854
    dump(dst/'done.json',dict(seed=seed,rotation=v,roles=roles,steps=len(ls),loss=loss,
        tokens=token_counts,history_sha=sha(dst/'observed.json'),background_seed=seed+31500))
    print('DONE',seed,v,time.asctime(),flush=True)
def main(swap=False):
    assert get(HOME/'vocab.json')==dict(stems=STEMS,suffix=SUFFIX,more=MORE,concepts=MCODES)
    bg=build_bg()
    for seed in SEEDS:
        base=HOME/'base'/str(seed)
        assert get(base/'done.json')['bg_sha']==sha(DATA/'background.jsonl')
        src=torch.load(base/'origin.pt',map_location='cpu',weights_only=True)
        stream=[]
        for i,(sz,rs) in enumerate(schedule(bg,seed+31500)[:384],1):
            if i%8==0 and i<=256:sz=max(48,sz)
            stream.append((sz,batch(rs,sz)))
        for v in range(4):train(seed,v,src,stream,swap)
        del src,stream
if __name__=='__main__':
    import sys
    main('--swap' in sys.argv)
