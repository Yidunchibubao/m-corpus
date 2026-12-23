from pathlib import Path
import pandas as pd,numpy as np
from hashlib import sha256
import json
D=Path(__file__).resolve().parent
load=lambda f:pd.read_csv(D/(f+'.csv'))
def save(df,name):
    df.to_csv(D/(name+'.csv'),encoding='utf-8-sig',float_format='%.10g')
def output(df,name):
    save(df,name);print(name,'\n',df.round(4).to_string())
dev=load('dev')
repro=load('reproduction')
d=load('cells')
ini=load('immediate')
t=load('trials')
assert len(dev)==96 and len(t)==24576 and len(d)==1536
assert sha256((D/'dev.csv').read_bytes()).hexdigest()==json.loads((D/'dev_lock.json').read_text())['dev']
key=['seed','rep','arm','permutation']
assert not dev.duplicated(key).any()
assert not d.duplicated(key+['word']).any()
assert (d[d.group=='dev'].groupby(key).direct.mean().sort_index()==dev.set_index(key).dev.sort_index()).all()
for col in ['direct','make']:
    ini[col]=(ini.decision==col).astype(int)
ini['either']=ini.direct+ini.make
ini=ini[ini.group.isin(['dev','held','target'])].copy()
d['either']=d.direct+d.make
mcols=['direct','make','either','solo','raw_V','p_V','p_finish','p_direct','end','wrong_make']
tab=d.groupby(['arm','group'])[mcols].mean()
output(tab,'rates')
output(ini.groupby('group')[['direct','make','either']].mean(),'baseline')
by=d.groupby(['group','seed','arm']).direct.mean().unstack()
by['initial']=ini.groupby(['group','seed']).direct.mean()
by['BA']=by.B-by.A;by['DC']=by.D-by.C;by['CA']=by.C-by.A;by['DB']=by.D-by.B
by['interaction']=by.DC-by.BA
save(by,'seed')
print(by.loc['dev'].round(4).to_string())
output(by.groupby(level=0).mean(),'effects')
save(d.groupby(['seed','rep','arm','permutation','group'])[mcols].mean(),'versions')
output(d.groupby(['arm','permutation','group']).direct.mean().unstack(),'orders')
output(dev.groupby('arm')[['nll','direct','make']].mean(),'controls')
for mult in [1,.25]:
    sub=d[d.arm.isin(list('AB' if mult==1 else 'CD'))]
    values=sub.groupby(['seed','rep','group','permutation']).direct.mean().unstack()
    spread=values.max(axis=1)-values.min(axis=1)
    out=pd.concat([values,spread.rename('range')],axis=1)
    save(out,'spread_'+str(mult))
    print('mean ranges',mult,spread.groupby(level=2).mean().to_dict())
strict=repro.query('diff0==0 and diff128==0')[['seed','rep']]
full=strict.groupby('seed').size().loc[lambda x:x==2].index
assert len(strict)==9 and len(full)==4
sens={}
for lab,df in [('all',d),('matched9',d.merge(strict)),('matched4seeds',d[d.seed.isin(full)]),('without1427',d[d.seed!=1427]),('1427',d[d.seed==1427])]:
    sens[lab]=df.groupby(['group','arm']).direct.mean().unstack()
output(pd.concat(sens),'sensitivity')
paired=t.merge(ini[['seed','rep','group','word','id','direct']],on=['seed','rep','group','word','id'],suffixes=['','_initial'],validate='many_to_one')
paired['kept']=paired.direct*paired.direct_initial
paired['loss']=(1-paired.direct)*paired.direct_initial
paired['gain']=paired.direct*(1-paired.direct_initial)
v=paired.groupby(['arm','group'])[['direct_initial','direct','kept','loss','gain']].mean()
v['retain']=v.kept/v.direct_initial
v['acquire']=v.gain/(1-v.direct_initial)
output(v,'retention')
save(paired.groupby(['arm','seed','group','permutation'])[['direct_initial','direct','kept','loss','gain']].mean(),'transition_seed')
print('1427',d[(d.seed==1427)&(d.group=='dev')].groupby('arm')[mcols].mean().round(4).to_string())
