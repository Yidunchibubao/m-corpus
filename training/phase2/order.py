"""Exploratory order contrast, same multiset per item across four permutations."""
from dose import *
import copy
TYPES=['SG_then_PL','PL_then_SG','alternate_end_PL','alternate_end_SG']
def training(seed,v):
    rows={}
    cond={w:TYPES[(i+v)%4] for i,w in enumerate(words[:4])}
    perm=random.Random(seed+603).sample(range(16),16)
    for j in range(32):
        ix=perm[(j+int(j>=16))%16]
        at=(j+1)*16
        rows[at]=[]
        for w,c in cond.items():
            pl={TYPES[0]:j>=16,TYPES[1]:j<16,TYPES[2]:j%2==1,TYPES[3]:j%2==0}[c]
            sample=CRIT[w][ix]
            rows[at].append((w,ix,sample['pl' if pl else 'sg'],sample['pm' if pl else 'm']))
        assert sum(r[3][2][-1][-1]=='PL' for r in rows[at])==2
    for w in cond:
        inputs=[text for batch in rows.values() for noun,ix,text,m in batch if noun==w]
        assert sorted(inputs)==sorted(r[key] for r in CRIT[w] for key in ['sg','pl'])
    return cond,rows
def main():
    bg=prepare()
    for seed in SEEDS:
        origin=torch.load(HERE/'base'/f'M_{seed}'/'origin.pt',weights_only=True,map_location='cpu')
        replayed,meta=replay(bg,seed,'M')
        assert meta==json.loads((HERE/'branches'/f'M_{seed}_replay.json').read_text())
        stream=[(s,tr.batch([tr.encode(*r) for r in rs],s)) for s,rs in replayed]
        for v in range(4):
            path=HERE/'order'/f'{seed}_{v}'
            if (path/'done.json').exists():continue
            path.mkdir(exist_ok=True,parents=True)
            cond,rows=training(seed,v)
            put(path/'observed.json',rows)
            tr.cool(78)
            torch.manual_seed(seed)
            net,opt,scale=setup(max(tr.codes.values())+1)
            net.load_state_dict(origin[0])
            opt.load_state_dict(copy.deepcopy(origin[1]))
            scale.load_state_dict(copy.deepcopy(origin[2]))
            for i,(sz,(x,y)) in enumerate(stream,1):
                if i%160==0:tr.cool(79)
                if i in rows:
                    u,z=tr.batch([tr.encode(r[2],r[3]) for r in rows[i]],sz)
                    x=torch.cat([x,u]);y=torch.cat([y,z])
                one(net,opt,scale,x,y,.000245)
                if i in (256,512):tr.evaluate(net,seed,i//16,2495+i,path)
            assert int(next(iter(opt.state.values()))['step'])==3007
            torch.save(net.state_dict(),path/'end.pt')
            put(path/'done.json',dict(seed=seed,v=v,cond=cond))
            print('ORDER',seed,v,flush=True)
if __name__=='__main__':main()
