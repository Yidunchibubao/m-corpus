"""Validate actual paired inputs and every saved evaluation. Standard library only."""
from pathlib import Path
import csv, json, hashlib, collections, math, statistics as st
ROOT=Path(__file__).resolve().parent
PRE=ROOT.parent/'phase2'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
SEEDS=[307,359,419]
MODES=['aligned','local']
DELAYS=[0,64,256]
PL=dict(child='children',mouse='mice',foot='feet',tooth='teeth')
def get(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(data):return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def groups(rows,*keys):
    db=collections.defaultdict(list)
    for r in rows:db[tuple(r[k] for k in keys)].append(r)
    for k,v in sorted(db.items()):yield dict(zip(keys,k)),v
def aggregate(rows,keys,metrics):
    return [dict(**label,**{k:st.mean(r[k] for r in group) for k in metrics}) for label,group in groups(rows,*keys)]
def folder(seed,v,mode):return ROOT/'runs'/f'{seed}_{v}_{mode}'
def readrows(p,delay):
    with (p/f'dose{delay}.csv').open() as h:r=list(csv.DictReader(h))
    assert len(r)==896
    return r
def audit(seed,v):
    orig=PRE/'base'/f'M_{seed}'
    assert get(orig/'done.json')['steps']==2495
    baseline=readrows(orig,0)
    labels=get(ROOT/f'background_{seed}.json')
    assert len(labels)==768
    records=[]
    for mode in MODES:
        path=folder(seed,v,mode)
        info=get(path/'done.json')
        assert (info['seed'],info['v'],info['mode'])==(seed,v,mode)
        assert info['steps']==768 and info['bg']==digest(labels)
        rs=get(path/'observed.json')
        assert digest(rs)==info['events']
        assert list(map(int,rs))==list(range(16,513,16))
        roles=info['roles']
        assert set(roles)==set(PL)
        focus='P' if mode=='aligned' else 'X'
        assert set(roles.values())=={focus,'E','B1','B2'}
        key=next(w for w in PL if roles[w]==focus)
        data=[]
        for step,batch in rs.items():
            shared=int(step)%32==0
            assert {r['word'] for r in batch}=={w for w in PL if shared or roles[w] in [focus,'E']}
            assert len({r['text'].rsplit(' ',1)[0] for r in batch})==1
            for r in batch:
                w=r['word']
                assert r['shared']==shared and r['m'][2][-1][:2]==['obj',w]
                surface=PL[w] if not shared and w==key else w
                assert r['text'].split()[-1]==surface+'.'
                if mode=='aligned' or w!=key:assert r['m'][2][-1][-1]==('SG' if surface==w else 'PL')
                data.append(r)
        assert len(data)==96
        for w in PL:
            for shared in (False,True):
                frames=[r['frame'] for r in data if r['word']==w and r['shared']==shared]
                assert sorted(frames)==(list(range(16)) if shared or not roles[w].startswith('B') else [])
        assert sum(r['m'][2][-1][-1]=='PL' for r in data)==16
        records.append(data)
        for delay in DELAYS:
            assert (path/f'delay{delay}.pt').is_file()
            for r,ref in zip(readrows(path,delay),baseline,strict=True):
                assert all(r[k]==ref[k] for k in ('seed','word','prefix','expected','test','num','group','explicit'))
                assert int(r['step'])==3007+delay and int(r['b'])==delay
                assert all(math.isfinite(float(r[k])) for k in ('reg_nll','gold_nll'))
                assert int(r['correct'])==int(r['greedy']==r['expected'])
                assert int(r['regular_hit'])==int(r['greedy']==r['word']+'s')
    changed=[]
    for a,b in zip(*records,strict=True):
        if a!=b:
            assert a['word']==key
            b['m'][2][-1][-1]=a['m'][2][-1][-1]
            assert a==b
            changed.append(a)
    assert len(changed)==16 and sum(r['shared'] for r in changed)==8
    assert sorted(collections.Counter(r['frame'] for r in changed).values())==[2]*8
    for field in [1,2]:
        assert sorted(collections.Counter(r['text'].split()[field] for r in changed).values())==[4]*4
    return dict(seed=seed,rotation=v,word=key,changes=len(changed),sentences=96,steps=768,bg=digest(labels))
def check(partial=False):
    audits=[]
    for seed in SEEDS:
        for v in range(4):
            if partial and not all((folder(seed,v,m)/'done.json').exists() for m in MODES):continue
            audits.append(audit(seed,v))
    if not partial:
        assert len(audits)==12
        write('audit',audits)
    print('Verified pairs:',len(audits))
if __name__=='__main__':
    import sys
    check('--partial' in sys.argv)
