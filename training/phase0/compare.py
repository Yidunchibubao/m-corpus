import csv,json,statistics
from pathlib import Path
from summarize import summarize,save
rows=[]
for seed in [17,41]:
    histories=[]
    for folder in ['runs','transfer']:
        p=Path(folder)/f's{seed}_e1_b32'
        run=json.loads((p/'run.json').read_text())
        assert run['steps']==2495 and run['skips']==0
        histories.append(run['schedule'])
        with (p/'dose32.csv').open() as f:allrows=list(csv.DictReader(f))
        for group in ['control','irregular']:
            for test in ['A','B','AB','C','ABC']:
                for explicit in ('False','True'):
                    data=[r for r in allrows if r['group']==group and r['test'] in test and r['explicit']==explicit]
                    rows.append(dict(seed=seed,variant=folder,group=group,test=test,explicit=explicit,**summarize(data)))
    assert histories[0]==histories[1]
save('diversity',rows)
def avg(rs,k):return round(statistics.mean(r[k] for r in rs),4)
for exp in ('False','True'):
    for var in ['runs','transfer']:
        for test in ('AB','C','ABC'):
            sub=[r for r in rows if r['variant']==var and r['test']==test and r['explicit']==exp]
            a=[r for r in sub if r['group']=='irregular'];b=[r for r in sub if r['group']=='control']
            print(exp,var,test,'irrSG ctrlSG ctrlPL irrRegPL irrRegNLL',avg(a,'singular'),avg(b,'singular'),
                  avg(b,'regularized'),avg(a,'regularized'),avg(a,'reg_NLL_PL'))
