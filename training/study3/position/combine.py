"""Cross-check exact generation and aggregate paired results without pooling prompts as seeds."""
from pathlib import Path
import csv,statistics as st,json,collections,hashlib
P=Path(__file__).resolve().parent
def load(p,f):
    with (p/(f+'.csv')).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def save(f,rows):
    with (P/(f+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(rs,key):return st.mean(float(r[key]) for r in rs)
def file_hash(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(p):
    rs=load(p,'examples')
    key=lambda r:(r['seed'],r['rep'],r['delay'],r['id'])
    q={key(r):r for r in load(p,'forced') if r['tag']=='plain'}
    assert len(q)==len(rs)==3072
    nc=0
    for r in rs:
        z=q[key(r)]
        assert all(z[k]==r[k] for k in ['position','word','group'])
        if r['outcome'] in ('make','other_start'):continue
        nc+=1
        for a,b in [('direct','top_object'),('stop','top_stop'),('adverb','top_adverb')]:
            assert (r['outcome']==a)==bool(int(z[b])),(r,z)
    return nc
def run():
    design=json.loads((P/'repeat/design.json').read_text())
    assert design['repeat']==file_hash(P/'REPEAT.md') and design['bg']==file_hash(P/'data/background.jsonl')
    batches={'initial':P,'repeat':P/'repeat'}
    cells=[];checks={}
    for batch,p in batches.items():
        checks[batch]=check(p)
        for r in load(p,'cells'):
            if r['delay']=='128':cells.append(dict(batch=batch,**r))
    assert len(cells)==192 and len({r['seed'] for r in cells})==6
    keys=['direct','make','stop','adverb','other_after_verb','other_start','first_V','p_stop','p_object','p_adverb','top_object','p_direct','solo','open_direct']
    results=[];individual=[];robust=[]
    for batch in ['initial','repeat','pooled']:
        rs=[r for r in cells if batch=='pooled' or r['batch']==batch]
        for g in ['dev','held','target']:
            sub=[r for r in rs if r['group']==g]
            by={k:[r for r in sub if r['position']==k] for k in ('front','post')}
            index=lambda r:(int(r['seed']),r['word'])
            assert sorted(map(index,by['front']))==sorted(map(index,by['post']))
            cols={k:[avg(by[side],k) for side in ('front','post')] for k in keys}
            n=len(sub)*8
            for i,side in enumerate(['front','post','diff']):
                row=dict(batch=batch,group=g,comparison=side,n_per_side=n,**{k:(v[i] if i<2 else v[1]-v[0]) for k,v in cols.items()})
                results.append(row)
                if i==2:print(batch,g,'delta direct, stop prob, correct object prob',*[round(row[k]*100,2) for k in ['direct','p_stop','p_object']])
            for unit in ('seed','word'):
                diffs=[]
                for item in sorted({r[unit] for r in sub},key=(int if unit=='seed' else str)):
                    val=lambda side,k:avg([r for r in by[side] if r[unit]==item],k)
                    delta={k:val('post',k)-val('front',k) for k in keys}
                    individual.append(dict(batch=batch,group=g,unit=unit,label=item,**delta))
                    diffs.append(delta)
                for k in ['direct','p_stop','p_object','p_direct']:
                    v=[d[k] for d in diffs]
                    robust.append(dict(batch=batch,group=g,unit=unit,metric=k,positive=sum(x>0 for x in v),
                        tied=sum(x==0 for x in v),negative=sum(x<0 for x in v),minimum=min(v),maximum=max(v),
                        leave_one_out_low=min((sum(v)-x)/(len(v)-1) for x in v),leave_one_out_high=max((sum(v)-x)/(len(v)-1) for x in v)))
    save('combined',results);save('individual',individual);save('robustness',robust)
    print('Matched forced/free when V chosen:',checks)
    (P/'consistency.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':run()
