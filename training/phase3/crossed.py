"""Exploratory: score fixed candidates under both number cues with stored models."""
from run import tr, torch, setup
from audit import *
import torch.nn.functional as F

@torch.no_grad()
def main():
    net,_,_=setup(max(tr.codes.values())+1)
    net.eval()
    experiments=[(i,r) for i,r in enumerate(tr.tests)
        if r['group']=='irregular' and not r['explicit'] and r['test'] in ('A','B')]
    assert len(experiments)==len(PL)*16*2  # four target nouns, paired number prompts
    inputs=[]
    for i,r in experiments:
        w=r['word']
        p=tr.prefix(r['m'])+list(r['prefix'].encode())
        for candidate in [w,PL[w],w+'s']:
            suffix=list((candidate+'.').encode())
            inputs.append((p+suffix[:-1],[-1]*(len(p)-1)+suffix))
    x,y=tr.batch(inputs,64)
    cells=[]
    for seed in SEEDS:
        for v in range(4):
            for mode in MODES:
                path=folder(seed,v,mode)
                roles=get(path/'done.json')['roles']
                for d in DELAYS:
                    net.load_state_dict(torch.load(path/f'delay{d}.pt',map_location='cpu',weights_only=True))
                    with torch.autocast('cuda',dtype=torch.float16):
                        loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none')
                    values=loss.view_as(y).sum(1).view(-1,3).cpu().tolist()
                    frozen=readrows(path,d)
                    buf=[];errors=[]
                    for (i,r),scores in zip(experiments,values,strict=True):
                        ref=frozen[i]
                        assert ref['word']==r['word'] and ref['prefix']==r['prefix'] and ref['num']==r['num']
                        errors.extend([abs(scores[2]-float(ref['reg_nll'])),abs(scores[int(r['num']=='PL')]-float(ref['gold_nll']))])
                        buf.append(dict(word=r['word'],num=r['num'],prefix=r['prefix'],
                                        singular=scores[0],plural=scores[1],regular=scores[2]))
                    assert max(errors)<.05,max(errors)
                    for label,sub in groups(buf,'word'):
                        sg,pl=[[r for r in sub if r['num']==n] for n in ('SG','PL')]
                        assert len(sg)==len(pl)==16 and [r['prefix'] for r in sg]==[r['prefix'] for r in pl]
                        # Positive switch: moving from SG to PL favors the plural over the singular.
                        avg=lambda rs,k:st.mean(r[k] for r in rs)
                        sg_odds=avg(sg,'singular')-avg(sg,'plural')
                        pl_odds=avg(pl,'singular')-avg(pl,'plural')
                        cells.append(dict(seed=seed,v=v,mode=mode,word=label['word'],delay=d,
                            role=roles[label['word']],switch=pl_odds-sg_odds,
                            legal_over_regular=avg(pl,'regular')-avg(pl,'plural'),
                            sg_log_odds=sg_odds,pl_log_odds=pl_odds,
                            reg_PL=avg(pl,'regular'),reg_SG=avg(sg,'regular'),
                            specificity=avg(pl,'regular')-avg(sg,'regular'),recheck=max(errors)))
    assert len(cells)==288
    write('crossed_cells',cells)
    keep=[r for r in cells if r['role'] in ['P','X']]
    for unit,title in [([],'crossed'),(['seed'],'crossed_seed')]:
        table=aggregate(keep,['delay','role']+unit,list(keep[0])[6:-1])
        write(title,table)
        if not unit:
            for r in table:print(r['delay'],r['role'],*(round(k,4) for k in list(r.values())[2:]))
    print('largest validation discrepancy',max(r['recheck'] for r in cells))
if __name__=='__main__':main()
