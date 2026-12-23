"""Exploratory error-NLL breakdown. Load final checkpoints, no update or decoding."""
from experiment import *
from analyze import split,aggregate,write
from net import Net,F
@torch.inference_mode()
def components():
    _,tests=make('main')
    rows=[];worst=0
    for inf in sorted((ROOT/'runs').glob('*/done.json')):
        cfg=json.loads(inf.read_text())
        set_mode(cfg['mode'])
        net=Net(max(tr.codes.values())+1)
        net.load_state_dict(torch.load(inf.parent/'end.pt',map_location='cpu',weights_only=True))
        net.cuda().eval()
        data=[];starts=[]
        for r in tests:
            p=tr.prefix(r['m'])+list(r['prefix'].encode())
            s=list((r['regular']+r['boundary']).encode())
            data.append((p+s[:-1],[-1]*(len(p)-1)+s))
            starts.append(len(p)-1)
        x,y=tr.batch(data,64)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=F.cross_entropy(net(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='none').reshape_as(y)
        scores=loss.cpu().tolist()
        with (inf.parent/'dose2495.csv').open() as f: saved=list(csv.DictReader(f))
        for r,ls,j,row in zip(tests,scores,starts,saved,strict=True):
            assert r['prefix']==row['prefix'] and r['word']==row['word']
            worst=max(worst,abs(sum(ls)-float(row['reg_nll'])))
            if r['group']!='irregular' or r['num']!='PL' or r['test']=='C':continue
            w=r['word'];k=j+len(w)
            assert r['regular']==w+'s' and r['boundary']=='.'
            rows.append(dict(model=cfg['mode'],seed=cfg['seed'],word=w,arm=cfg['arms'][w],
                         explicit=r['explicit'],stem=sum(ls[j:k]),suffix=ls[k],boundary=ls[k+1]))
    print('max absolute deviation in nats',worst)
    assert worst<0.005
    cmp=[]
    fields=['stem','suffix','boundary']
    scores=aggregate(rows,['model','seed','word','explicit','arm'],fields)
    for meta,block in split(scores,['model','seed','word','explicit']):
        arms={r['arm']:r for r in block}
        if len(arms)<4:continue
        for pair in ('PE','PB','EB'):
            d={k:arms[pair[0]][k]-arms[pair[1]][k] for k in fields}
            cmp.append(dict(**meta,contrast=pair,**d,total=sum(d.values())))
    write('components_paired.csv',cmp)
    table=aggregate(cmp,['model','explicit','contrast'],fields+['total'])
    write('components.csv',table)
    for r in table:
        if r['model']=='M':print(r)
if __name__=='__main__':components()
