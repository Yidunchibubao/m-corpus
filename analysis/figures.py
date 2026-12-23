from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1]
r=root/'results';f=root/'figures';f.mkdir(exist_ok=True)
ink='#183950'; teal='#02796b'; red='#b04627'; grey='#536773'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'text.color':ink,'xtick.color':ink,'ytick.color':grey})
df=pd.read_csv(r/'posterior.csv').query('prior_mean_sd==5 and prior_scale==1')
fig,axes=plt.subplots(1,3,figsize=(10,3.8))
fig.subplots_adjust(left=.085,right=.98,bottom=.15,top=.83,wspace=.41)
for ax,(study,title,s) in zip(axes,[('noun','Noun plurals',(-3,6.3)),('adj16','Comparatives',(-2,14)),('verb','Causatives (diagnostic)',(-2.6,6))]):
    ax.set_title(title,pad=14,color=ink,weight='bold',size=12)
    ax.axvline(0,color='#9daeb9',ls='--',zorder=0)
    for j,k in enumerate(['PB','PE','EB','PX']):
        row=df[(df.study==study)&(df.effect==k)].iloc[0]
        color=teal if row.lo>0 else ink
        ax.plot([row.lo,row.hi],[3-j,3-j],lw=3,color=color)
        ax.scatter(row['mean'],3-j,s=45,color=color,zorder=3)
        ax.text(row['mean'],3-j+.20,f"{row['mean']:+.2f}",ha='center',fontsize=10)
    ax.set_yticks([3,2,1,0],['P−B','P−E','E−B','P−X'])
    ax.set_xlim(*s);ax.set_ylim(-.35,3.55)
fig.savefig(f/'effects.png',dpi=215);plt.close(fig)
ret=pd.read_csv(r/'delay.csv').query("group=='dev'")
fig,axes=plt.subplots(1,2,figsize=(10,3.9))
fig.subplots_adjust(left=.15,right=.985,bottom=.22,top=.82,wspace=.42)
ax=axes[0];y=np.arange(4)[::-1]
ax.set_title('Complete direct forms (%)',loc='left',pad=17,weight='bold',color=ink,size=12)
ax.axvline(40,color=red,lw=1,ls='--')
for x,col in [('kept',ink),('gained',teal)]:
    ax.barh(y,ret[x]*100,left=0 if x=='kept' else ret.kept*100,color=col,height=.52,label='Retained' if x=='kept' else 'New')
for k,(a,b) in enumerate(zip(ret.kept,ret.gained)):
    ax.text(a*50,3-k,f'{100*a:.1f}',color='white',ha='center',va='center',fontsize=10)
    ax.text(48,3-k,f'{(a+b)*100:.1f}',ha='right',va='center',fontsize=10)
ax.set_yticks(y,['Original, full','Shuffled, full','Original, ¼','Shuffled, ¼'])
ax.legend(loc='lower left',bbox_to_anchor=(-.04,-.35),frameon=False,ncol=2,fontsize=10)
ax.set_xlim(0,49);ax.set_xticks([0,10,20,30,40])
ax=axes[1];ax.set_title('Range across orders (pp)',loc='left',pad=17,weight='bold',color=ink,size=12)
dd=pd.read_csv(r/'spread.csv')
for z,(name,col) in enumerate([('original',ink),('quarter',teal)]):
    v=dd[dd.schedule==name].set_index('group').loc[['dev','held','target'],'range'].values*100
    loc=np.arange(3)[::-1]+.15-.3*z
    ax.barh(loc,v,color=col,height=.23,label=['Full rate','Quarter rate'][z])
    for h,l in zip(v,loc):ax.text(h+.35,l,f'{h:.1f}',va='center',fontsize=10)
ax.set_yticks([2,1,0],['Dev','Held out','Target'])
ax.set_xlim(0,30);ax.legend(loc='lower left',bbox_to_anchor=(-.04,-.35),frameon=False,ncol=2,fontsize=10)
fig.savefig(f/'delay.png',dpi=215);plt.close(fig)
