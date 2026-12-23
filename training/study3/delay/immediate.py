from run import *
def immediate():
    assert (D/'dev_lock.json').is_file()
    rows=[];audit=[]
    obj=net.setup(1)[0]
    for s,r in cases():
        p=origin(s,r)
        obj.load_state_dict(load(p/'immediate.pt'))
        now=D/'initial'/str(s)/r
        now.mkdir(parents=True,exist_ok=True)
        for groupname,path,ini,delayed in [
                ('dev',previous(s,r),m.table(p/'test0.csv'),m.table(D/'runs'/str(s)/r/'A0'/'test128.csv')),
                ('test',m.DEST/r/'test'/str(s),evaluate(obj,now,False),m.table(D/'runs'/str(s)/r/'A0'/'test'/'test128.csv'))]:
            for d,rs in [(0,ini),(128,delayed)]:
                old=m.table(path/f'test{d}.csv')
                assert [(t['id'],t['prompt']) for t in old]==[(t['id'],t['prompt']) for t in rs]
                for g in sorted(set(t['group'] for t in rs)):
                    pairs=[(u,v) for u,v in zip(old,rs) if v['group']==g]
                    audit.append(dict(seed=s,rep=r,delay=d,group=g,n=len(pairs),raw_diff=sum(u['raw']!=v['raw'] for u,v in pairs),decision_diff=sum(u['decision']!=v['decision'] for u,v in pairs),direct_diff=sum((u['decision']=='direct')!=(v['decision']=='direct') for u,v in pairs if v['prompt']=='cause')))
            for t in ini:
                if t['prompt']=='cause':rows.append(dict(seed=s,rep=r,group=t['group'],id=t['id'],word=t['word'],raw=t['raw'],decision=t['decision']))
    m.save(D/'immediate.csv',rows)
    m.save(D/'match.csv',audit)
    print([x for x in audit if x['raw_diff']])
if __name__=='__main__':immediate()
