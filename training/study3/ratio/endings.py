"""Post hoc: contrast early termination against identity of the second participant."""
from trial import *
from assess import agg,table
@torch.no_grad()
def main():
    data=table(HERE/'path_examples.csv')
    rows=[]
    obj=net.setup(0)[0].eval()
    for c,s in itertools.product(RATES,SEEDS):
        obj.load_state_dict(torch.load(HERE/c/'base'/str(s)/'origin.pt',map_location='cpu',weights_only=True)[0])
        tests={g:read(HERE/c/g/'tests.json') for g in ('dev','test')}
        sub=[r for r in data if r['condition']==c and int(r['seed'])==s]
        inputs=[];meta=[]
        for r in sub:
            t=tests['dev' if r['group']=='dev' else 'test'][int(r['id'])]
            a,b,u,w,rel=t['cm']
            assert w==r['word'] and rel=='cause'
            pool=NAMES[4:8] if t['test']=='A' else NAMES[12:16]
            alt=pool[(pool.index(b)+1)%4]
            assert alt!=b and alt!=a
            for y in (b,alt):
                p=net.mp([a,y,u,w,'cause'])+net.tokens(f'{a} {u} {w} {y}')
                assert p[-3:]==[net.SURFACE[w],32,net.SURFACE[y]]
                inputs.append((p,[-1]*len(p)))
            meta.append((t,a,b,u,w,alt))
        x,_=net.batch(inputs,32)
        n=len(inputs[0][0])
        assert len(inputs)==512 and all(len(p)==n for p,_ in inputs)
        with torch.autocast('cuda',dtype=torch.float16):
            dist=obj(x)[:,n-3:n].float().softmax(-1).cpu().numpy()
        for i,(r,(t,a,b,u,w,alt)) in enumerate(zip(sub,meta,strict=True)):
            z,h=dist[i*2:i*2+2]
            orig=net.SURFACE[b];swap=net.SURFACE[alt]
            raw=r['raw']
            first=raw.startswith(f'{a} {u} {w} ') or raw.startswith(f'{a} {u} {w}.')
            omitted=raw.startswith(f'{a} {u} {w}.')
            rows.append(dict(condition=c,seed=s,group=r['group'],word=w,test=t['test'],id=r['id'],original=b,swap=alt,
                started=int(first),omitted=int(omitted),direct=int(r['decision']=='direct'),make=int(r['decision']=='make'),
                residual=int(r['decision']=='other' and not omitted),
                forced_stop=int(z[0].argmax()==46),forced_space=int(z[0].argmax()==32),
                after_space=int(z[1].argmax()==orig and z[2].argmax()==46),
                both_names=int(z[1].argmax()==orig and h[1].argmax()==swap),
                prob_stop=float(z[0,46]),prob_space=float(z[0,32]),prob_name=float(z[1,orig])))
    assert len(rows)==2304
    keys=list(rows[0])[8:]
    save(HERE/'ending_details.csv',rows)
    summary=agg(rows,['condition','group'],keys)
    save(HERE/'endings.csv',summary)
    save(HERE/'ending_seeds.csv',agg(rows,['condition','group','seed'],keys))
    for r in summary:
        assert abs(sum(r[k] for k in ['omitted','direct','make','residual'])-1)<1e-7
        print(r['condition'],r['group'],*[round(r[k],4) for k in keys])
if __name__=='__main__':main()
