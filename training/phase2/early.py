"""Post hoc: replay only the first 64 updates of the 128-exposure branch.
At step 64 the frozen scores must match those previously saved at dose 16.
"""
from dose import *
import copy
def replay_early(recheck=False):
    bg=prepare()
    for seed in SEEDS:
        if recheck and all(json.loads((HERE/'early'/f'M_{seed}_{v}_128'/'done.json').read_text())['match'] for v in range(4)):
            continue
        # Same checkpoints as primary M branches. Avoid relabeling, resampling or changing weights.
        mode='M'
        source=torch.load(HERE/'base'/f'{mode}_{seed}'/'origin.pt',map_location='cpu',weights_only=True)
        stream,stats=replay(bg,seed,mode)
        rows=[(s,tr.batch([tr.encode(*r) for r in batch],s)) for s,batch in stream[:64]]
        for v in range(4):
            folder=f'{mode}_{seed}_{v}_128'
            orig=HERE/'branches'/folder
            out=HERE/'early'/folder
            if recheck:
                if json.loads((out/'done.json').read_text())['match']:continue
                out=HERE/'early_retry'/folder
            if (out/'done.json').exists():continue
            out.mkdir(exist_ok=True,parents=True)
            tr.cool(78)
            torch.manual_seed(seed)
            net,opt,scale=setup(max(tr.codes.values())+1)
            net.load_state_dict(source[0]);opt.load_state_dict(copy.deepcopy(source[1]))
            scale.load_state_dict(copy.deepcopy(source[2]))
            extra=json.loads((orig/'observed.json').read_text())
            for i,(sz,(x,y)) in enumerate(rows,1):
                if str(i) in extra:
                    u,z=tr.batch([tr.encode(r[-2],r[-1]) for r in extra[str(i)]],sz)
                    x=torch.cat([x,u]);y=torch.cat([y,z])
                one(net,opt,scale,x,y,.000245)
                if i in (4,8,16,32,48,64):tr.evaluate(net,seed,i//4,2495+i,out)
            def read16(path):
                with (path/'dose16.csv').open() as f:return list(csv.DictReader(f))
            a,b=read16(orig),read16(out)
            err=max(abs(float(x[k])-float(y[k])) for x,y in zip(a,b,strict=True) for k in ['reg_nll','gold_nll'])
            changes=sum(x['greedy']!=y['greedy'] for x,y in zip(a,b,strict=True))
            ok=changes==0 and err<.005
            put(out/'done.json',dict(replay_error=err,changed_outputs=changes,match=ok))
            print('REPLAY',folder,err,changes,flush=True)
if __name__=='__main__':
    import sys
    replay_early('--recheck' in sys.argv)
