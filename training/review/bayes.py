"""Balanced crossed random effects on paired contrasts. No external samplers."""
from pathlib import Path
import csv, math, itertools
import numpy as np
from scipy.special import ndtr,logsumexp,roots_legendre
from scipy.optimize import brentq
from scipy.stats import multivariate_normal
D=Path(__file__).resolve().parent
def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with open(D/name,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sample():
    for study,file,d in [('noun','phase3/results/pairs',256),('adj16','study2/results/paired',128),('verb','study3/results/contrasts',128)]:
        sub=[r for r in read(D.parent/(file+'.csv')) if r['delay']==str(d) and r['probe']=='AB' and r.get('cue','neutral')=='neutral' and r.get('group','target')=='target']
        seeds=sorted({r['seed'] for r in sub});words=sorted({r['word'] for r in sub})
        by={(r['seed'],r['word']):r for r in sub}
        assert len(by)==len(sub)==len(words)*len(seeds) and len(seeds)==3
        X={}
        for eff in ['PB','EB','PE','PX']:
            key=eff+('_S' if study!='noun' else '')
            X[eff]=np.array([[float(by[s,w][key]) for w in words] for s in seeds])
            assert abs(X[eff].mean()-float(next(row for row in read(D/'sensitivity.csv') if row['effect']==eff and row['study']==study)['estimate']))<1e-9
        assert np.allclose(X['PB']-X['EB'],X['PE'],atol=1.e-8,rtol=0)
        for eff,x in X.items():yield study,eff,x
def eigen(x):
    s,w=x.shape
    avg=x.mean();row=x.mean(1,keepdims=True)-avg;col=x.mean(0,keepdims=True)-avg
    sums=[s*w*avg**2,w*np.sum(row**2),s*np.sum(col**2),np.sum((x-avg-row-col)**2)]
    assert abs(sum(sums)-np.sum(x*x))<1e-8
    return sums,[1,s-1,w-1,(s-1)*(w-1)]
def loglike(x,a,b,e,tau):
    s,w=x.shape
    sums,dims=eigen(x)
    eigenvals=(e+w*a+s*b+s*w*tau**2,e+w*a,e+s*b,e)
    return -.5*sum(k*np.log(v)+q/v for v,k,q in zip(eigenvals,dims,sums))
def verify(x):
    s,w=x.shape
    a,b,e,tau=.46,.19,1.17,5.
    cov=e*np.eye(x.size)+a*np.kron(np.eye(s),np.ones((w,w)))+b*np.kron(np.ones((s,s)),np.eye(w))+tau**2
    direct=multivariate_normal.logpdf(x.flatten(),cov=cov)
    return abs(direct-(loglike(x,a,b,e,tau)-x.size*.5*np.log(2*np.pi)))
def fit(x,tau,h,n):
    # Gauss-Legendre on [0,10] (half-normal units), normalizer cancels.
    v,w=roots_legendre(n);u=5*(v+1);lp=np.log(w)-u*u/2
    a,b,e=np.ix_(*([(h*u)**2]*3))
    l=loglike(x,a,b,e,tau)+lp[:,None,None]+lp[None,:,None]+lp[None,None,:]
    wt=np.exp(l-logsumexp(l))
    var=e/x.size+a/x.shape[0]+b/x.shape[1]
    mu=x.mean()*tau**2/(tau**2+var)
    sd=np.sqrt(tau**2*var/(tau**2+var))
    sel=wt>1e-16
    wt,mu,sd=wt[sel],mu[sel],sd[sel]
    assert 1-wt.sum()<1.e-9
    wt=wt/wt.sum()
    def cdf(z):return np.sum(wt*ndtr((z-mu)/sd))
    def q(p):return brentq(lambda z:cdf(z)-p,-120,120)
    result=dict(observed=x.mean(),mean=np.sum(mu*wt),lo=q(.025),hi=q(.975),positive=1-cdf(0))
    for t in [.1,.2,.5]:
        result['within_'+str(t)]=cdf(t)-cdf(-t)
        result['above_'+str(t)]=1-cdf(t)
    return result
if __name__=='__main__':
    rows=[];checks=[]
    for study,eff,x in sample():
        diff=verify(x);assert diff<1.e-7
        for tau,h in [(5,1),(2,1),(10,1),(5,.5),(5,2)]:
            slow=fit(x,tau,h,72)
            fast=fit(x,tau,h,48)
            err=max(abs(slow[k]-fast[k]) for k in slow)
            if err>.0001:
                fast=slow;slow=fit(x,tau,h,112)
                err=max(abs(slow[k]-fast[k]) for k in slow)
            checks.append(dict(study=study,effect=eff,prior_mean_sd=tau,prior_scale=h,grid_err=err,likelihood_error=diff))
            rows.append(dict(study=study,effect=eff,prior_mean_sd=tau,prior_scale=h,**slow))
            if (tau,h)==(5,1):print(study,eff,np.round(list(slow.values()),4),flush=True)
    print('max errors',max(r['grid_err'] for r in checks),max(r['likelihood_error'] for r in checks))
    write('posterior.csv',rows);write('integral_checks.csv',checks)
