from audit import *
def classify(r,t):
    if r['decision']!='other':return r['decision']
    a,b,m,w,rel=t['cm']
    sentence=r['raw'].split('.')[0]
    if sentence==f'{a} {m} {w}':return 'no_patient'
    if sentence.startswith(f'{a} {m} make {b} '):return 'make_other_verb'
    if sentence.startswith(f'{a} {m} make '):return 'make_other_object'
    if sentence.startswith(f'{a} {m} {w} '):return 'direct_other_end'
    return 'unclassified'
def collect(seeds):
    rows=[];controls=[];errors=[]
    tests=read(DATA/'tests.json')
    for s in seeds:
        for v,mode,d in itertools.product(range(4),('aligned','local'),(0,128)):
            path=folder(s,v,mode);cfg=read(path/'done.json')
            meta=dict(seed=s,v=v,mode=mode,delay=d)
            data=checked(path,d)
            for label,rs in group(data,['group','word']):
                w=label['word']
                if w not in T:
                    controls.append(dict(**meta,**label,**metrics(rs)))
                    continue
                role=cfg['roles'][w]
                for probe in ('A','B','AB'):
                    sub=[r for r in rs if r['test'] in probe or r['test']=='S']
                    # Single-person tests are the same pooled diagnostic across A and B.
                    m=metrics(sub)
                    error=collections.Counter()
                    for r in sub:
                        if r['prompt']!='cause':continue
                        cat=classify(r,tests[int(r['id'])])
                        error[cat]+=1
                        if probe=='AB':
                            errors.append(dict(**meta,word=w,arm=role,id=r['id'],frame=r['prefix'],raw=r['raw'],
                                direct=tests[int(r['id'])]['direct'],make=tests[int(r['id'])]['make'],category=cat))
                    for k in ['no_patient','make_other_verb','make_other_object','direct_other_end','unclassified']:
                        m[k]=error[k]/sum(error.values())
                    assert abs(m['make']+m['direct']+m['other']-1)<1e-6
                    rows.append(dict(**meta,word=w,arm=role,probe=probe,**m))
    return rows,controls,errors
def flags(r):
    return dict(suppression=all(r[k+'_S']>0 and r[k+'_direct']<0 for k in ['PB','PE','PJ']),
        semantic=r['PX_S']>0 and r['PX_direct']<0 and r['PX_make']>0 and r['PX_pair']>0,
        preservation=r['PB_solo']>=-.05 and r['PB_solo_cost']<=.20)
def compare(partial=False):
    seeds=[s for s in SEEDS if all((folder(s,v,k)/'done.json').exists() for v in range(4) for k in ('aligned','local'))]
    audit(partial)
    if not seeds:return
    cells,controls,err=collect(seeds)
    def output(k,rs):
        if not partial:write(k,rs)
    output('cells',cells);output('outputs',err)
    output('controls',agg(controls,['group','delay','mode'],list(controls[0])[6:]))
    met=list(cells[0])[7:]
    assert met[0]=='direct'
    contrasts=[];long=[]
    for fields,rs in group(cells,['delay','probe','seed','word']):
        assert len(rs)==8
        a={}
        for r in rs:
            role=r['arm']+('X' if r['mode']=='local' and r['arm']!='X' else '')
            a[role]=r
            long.append(dict(**fields,arm=role,**{k:r[k] for k in met}))
        assert set(a)==set(['P','B','J','E','X','BX','JX','EX']) and a['P']['v']==a['X']['v']
        diff={}
        for left,right in [('P','B'),('P','E'),('P','J'),('P','X'),('E','B'),('J','B'),('X','BX')]:
            for k in ['S','open_S','direct','make','solo','solo_cost','pair','open_direct','open_make']:
                diff[left+right+'_'+k]=a[left][k]-a[right][k]
        diff['adjusted_S']=diff['PB_S']-diff['XBX_S']
        contrasts.append(dict(**fields,**diff))
    output('contrasts',contrasts)
    cols=list(diff)
    for key,unit in [('overall',[]),('seed',['seed']),('word',['word']),('probe',['probe'])]:
        select=lambda rs:[r for r in rs if unit==['probe'] or r['probe']=='AB']
        rates=agg(select(long),['delay']+unit+['arm'],met)
        effects=agg(select(contrasts),['delay']+unit,cols)
        output(key+'_rates',rates)
        output(key+'_effects',[dict(**r,**flags(r)) for r in effects])
        if not unit:
            print('seeds',seeds)
            for r in rates:
                if r['arm'] in ('P','B','E','J','X'):
                    print(r['delay'],r['arm'],*[round(r[k],3) for k in ['direct','make','other','S','solo','open_direct','open_make','open_joint','joint','pair']])
            for r in effects:print(r['delay'],*[round(r[k+'_S'],3) for k in ['PB','PE','PJ','EB','JB','PX']],flags(r))
    leave=[]
    for w in T:
        for r in agg([r for r in contrasts if r['word']!=w and r['probe']=='AB'],['delay'],cols):
            leave.append(dict(omitted=w,**r,**flags(r)))
    output('leave_one_out',leave)
if __name__=='__main__':compare('--partial' in sys.argv)
