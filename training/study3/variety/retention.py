"""Exploratory paired transitions between the two recorded test times."""
from compare_order import *
def main():
    rows=load('examples')
    changes=[]
    for meta,sub in groups(rows,['batch','seed','rep','group','word','test','id']):
        assert len(sub)==2
        a,b=sorted(sub,key=lambda x:int(x['delay']))
        assert a['delay']=='0' and b['delay']=='128'
        def stage(r):
            if r['outcome']=='direct':return 'direct'
            if r['raw_V']=='1':return 'unfinished'
            return 'different_start'
        start,end=stage(a),stage(b)
        transition='kept' if start==end=='direct' else 'lost' if start=='direct' else 'gained' if end=='direct' else 'neither'
        v,w=[float(r['p_V']) for r in [a,b]]
        u,z=[float(r['p_finish']) for r in [a,b]]
        changes.append(dict(**meta,start=start,end=end,transition=transition,before=a['outcome'],after=b['outcome'],
            text_before=a['raw'],text_after=b['raw'],change=int(end=='direct')-int(start=='direct'),
            selection=(w-v)*(z+u)/2,completion=(z-u)*(w+v)/2,change_prob=w*z-v*u,delta_v=w-v,delta_finish=z-u))
    assert len(changes)==3072
    write('time_pairs',changes)
    summary=[]
    for unit in ['all','seed','word']:
        for x,sub in groups(changes,['group']+([] if unit=='all' else [unit])):
            cnt=collections.Counter(r['transition'] for r in sub)
            row=dict(group=x['group'],unit=unit,label=x.get(unit,'all'),n=len(sub),**{k:cnt[k] for k in ['kept','lost','gained','neither']})
            row['net']=cnt['gained']-cnt['lost']
            for step in ('different_start','unfinished'):
                row[step+'_loss']=sum(r['transition']=='lost' and r['end']==step for r in sub)
                row[step+'_gain']=sum(r['transition']=='gained' and r['start']==step for r in sub)
            for k in ['selection','completion','change_prob','delta_v','delta_finish']:
                row[k]=st.mean(r[k] for r in sub)
            assert abs(row['change_prob']-row['selection']-row['completion'])<1e-9
            summary.append(row)
            if unit=='all' or (unit=='seed' and x['group']=='dev'):print(x,*(row[k] for k in ('kept','lost','gained','net','different_start_loss','different_start_gain','unfinished_loss','unfinished_gain')),*[round(row[k]*100,2) for k in ['selection','completion','change_prob','delta_v','delta_finish']])
    write('retention',summary)
    write('transitions',[dict(**meta,count=len(rs)) for meta,rs in groups(changes,['group','before','after'])])
if __name__=='__main__':main()
