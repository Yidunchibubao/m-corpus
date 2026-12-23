"""Audit matched arms and calculate within-word and within-seed contrasts."""
from baseline import *
RUNS=ROOT/'morph'/'runs'
MODES=['aligned','local']
def folder(seed,v,mode):return RUNS/f'{seed}_{v}_{mode}'
def check(seed,v):
    records=[]
    for mode in MODES:
        path=folder(seed,v,mode)
        cfg=read(path/'done.json');log=read(path/'observed.json')
        assert cfg['history_sha']==sha(path/'observed.json')
        assert (cfg['seed'],cfg['rotation'],cfg['mode'],cfg['steps'],cfg['background_seed'])==(seed,v,mode,384,seed+31500)
        assert list(map(int,log))==list(range(8,257,8))
        roles=cfg['roles'];focus='P' if mode=='aligned' else 'X'
        assert set(roles)==set(FOCUS)
        for g in [TARGET,DUAL]:
            assert [roles[w] for w in g]==[[focus,'E','B1','B2'][(j+v)%4] for j in range(len(g))]
        frames=collections.defaultdict(list)
        rows=[]
        for tick,batch in log.items():
            shared=int(tick)%16==0
            assert len(batch)==(16 if shared else 6)
            assert len({r[0] for r in batch})==1
            for j,t,m in batch:
                w=m[2];arm=roles[w]
                assert shared or arm in [focus,'E']
                expect=row(w,*TRAIN[j],'more' if not shared and arm==focus else 'base')
                assert t==expect[0] and m[:3]==expect[1][:3]
                assert m[3] in [0,1]
                if arm!='X':assert m==expect[1]
                frames[w,shared].append(j)
                rows.append([tick,j,t,m])
        for w in FOCUS:
            assert sorted(frames[w,True])==list(range(16))
            assert sorted(frames[w,False])==(list(range(16)) if roles[w] in [focus,'E'] else [])
        assert sum(r[-1][-1] for r in rows)==48
        records.append(rows)
        for d in [0,128]:
            assert (path/f'delay{d}.pt').is_file()
            assert (path/f'test{d}.csv').is_file()
    swapped=collections.defaultdict(list)
    for a,b in zip(*records,strict=True):
        assert a[:3]==b[:3] and a[3][:3]==b[3][:3]
        if a!=b:swapped[a[3][2]].append(a)
    assert set(swapped)=={w for w in FOCUS if roles[w]=='X'}
    for w,rs in swapped.items():
        assert len(rs)==16 and sum(r[3][-1] for r in rs)==8
        assert sorted(collections.Counter(r[1] for r in rs).values())==[2]*8
        for position in [0,1]:
            assert sorted(collections.Counter(r[3][position] for r in rs).values())==[4]*4
    return dict(seed=seed,v=v,critical=len(records[0]),swaps=sum(map(len,swapped.values())),targets=' '.join(swapped))
def collect(low=False):
    def output(key,rs):save(('low_' if low else '')+key,rs)
    audits=[];cells=[];control=[];outputs=[]
    for seed,v in product(SEEDS,range(4)):
        if low:
            left,right=[ROOT/'morph'/'low'/f'{seed}_{v}_{m}' for m in MODES]
            full=read(folder(seed,v,'aligned')/'observed.json')
            x,y=[read(p/'observed.json') for p in (left,right)]
            assert x=={n:rs for n,rs in full.items() if int(n)<=64} and list(x)==list(y)
            changes=collections.Counter()
            for mode,p in zip(MODES,(left,right)):
                cfg=read(p/'done.json')
                assert cfg['steps']==192 and cfg['history_sha']==sha(p/'observed.json')
                assert cfg['roles']==read(folder(seed,v,mode)/'done.json')['roles']
            for n in x:
                for a,b in zip(x[n],y[n],strict=True):
                    if a!=b:
                        assert a[:2]==b[:2] and a[2][:3]==b[2][:3] and a[2][-1]+b[2][-1]==1
                        w=a[2][2]
                        assert cfg['roles'][w]=='X'
                        changes[w,a[2][-1]]+=1
            assert len(changes)==6 and set(changes.values())=={2}
            audits.append(dict(seed=seed,v=v,critical=sum(map(len,x.values())),swaps=sum(changes.values())))
        else:audits.append(check(seed,v))
        for mode in MODES:
            path=(ROOT/'morph'/'low'/f'{seed}_{v}_{mode}') if low else folder(seed,v,mode)
            roles=read(path/'done.json')['roles']
            for d in [0,128]:
                rs=checked(path/f'test{d}.csv')
                meta=dict(seed=seed,v=v,mode=mode,delay=d)
                for label,sub in group(rs,['group']):
                    if label['group'] in ['trained_er','trained_more','held']:
                        m=metrics(sub)
                        control.append(dict(**meta,**label,**{k:m[k] for k in ['base','er','more','fallback','other','double']}))
                        continue
                    for g,ss in group(sub,['word']):
                        w=g['word']
                        role=roles[w]
                        assert len(ss)==32
                        for probe in ['A','B','AB']:
                            sel=[r for r in ss if r['test'] in probe]
                            cells.append(dict(**meta,**label,word=w,role=role,probe=probe,**metrics(sel)))
                        for r in ss:
                            if r['degree']=='1':
                                outputs.append(dict(**meta,word=w,role=role,context=r['prefix'],output=r['response'],category=r['category']))
    output('audit',audits);output('cells',cells);output('outputs',outputs)
    output('controls',means(control,['mode','group','delay'],list(control[0])[5:]))
    return cells
def compare(cells,low=False):
    def output(key,rs):save(('low_' if low else '')+key,rs)
    met=list(cells[0])[8:]
    assert met[0]=='base'
    long=[];delta=[]
    for label,rs in group(cells,['group','delay','probe','seed','word']):
        assert len(rs)==8
        val={}
        for mode,focus,b,e in [('aligned','P','B','E'),('local','X','BX','EX')]:
            data={r['role']:r for r in rs if r['mode']==mode}
            assert set(data)=={focus,'B1','B2','E'}
            val[focus]=data[focus];val[e]=data['E']
            val[b]={k:(data['B1'][k]+data['B2'][k])/2 for k in met}
        assert val['P']['v']==val['X']['v']
        for arm,r in val.items():
            assert abs(r['er']+r['more']+r['fallback']+r['other']-1)<1e-7
            assert r['double']<=r['other']
            long.append(dict(**label,arm=arm,**{k:r[k] for k in met}))
        diff=dict(**label)
        for a,b in [('P','B'),('P','E'),('E','B'),('P','X'),('X','BX'),('EX','BX')]:
            for k in ['S','er','more','base','base_cost','pair','stem','suffix','double','gate_prob','more_cost']:
                diff[a+b+'_'+k]=val[a][k]-val[b][k]
            assert abs(diff[a+b+'_S']-diff[a+b+'_stem']-diff[a+b+'_suffix'])<1e-5
        diff['adjusted_S']=diff['PB_S']-diff['XBX_S']
        delta.append(diff)
    output('arm_cells',long);output('paired',delta)
    contrasts=list(delta[0])[5:]
    def flags(r):
        return dict(suppression=r['PB_S']>0 and r['PE_S']>0 and r['PB_er']<0 and r['PE_er']<0,
            semantic=r['PX_S']>0 and r['PX_er']<0 and r['PX_more']>0 and r['PX_pair']>0,
            preservation=r['PB_base']>=-.05 and r['PB_base_cost']<=.20)
    def main(rows):return [r for r in rows if r['probe']=='AB']
    for title,keys in [('overall',[]),('seed',['seed']),('word',['word']),('probe',['probe'])]:
        f=(lambda rows:rows) if title=='probe' else main
        dims=['group','delay']+keys
        rates=means(f(long),dims+['arm'],met)
        stats=means(f(delta),dims,contrasts)
        output(title+'_rates',rates);output(title+'_effects',[dict(**r,**flags(r)) for r in stats])
        if not keys:
            for r in rates:
                if r['arm'] in ['P','X','E','B']:print(r['group'],r['delay'],r['arm'],*[round(r[k],4) for k in ['er','more','base','pair','double','S']])
            for r in stats:print(r['group'],r['delay'],*[round(r[k],4) for k in ['PB_S','PE_S','EB_S','PX_S','PX_stem','PX_suffix','PB_base_cost']],flags(r))
    leave=[]
    for w in TARGET:
        sub=[r for r in main(delta) if r['word']!=w and r['group']=='target']
        for r in means(sub,['delay'],contrasts):
            leave.append(dict(omitted=w,**r,**flags(r)))
    output('sensitivity',leave)
if __name__=='__main__':
    import sys
    low='--low' in sys.argv
    compare(collect(low),low)
