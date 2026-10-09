"""Tie-safe empirical threshold references and paired-root uncertainty."""
import numpy as np
from scipy.stats import norm


def thresholds(scores):
    values=np.unique(np.asarray(scores,dtype=float))
    if not len(values) or not np.isfinite(values).all():raise ValueError('Finite nonempty scores required')
    mids=values[:-1]+(values[1:]-values[:-1])/2
    return np.r_[-np.inf,mids,np.inf]


def policy_matrix(scores,k):
    s=np.asarray(scores);k=np.asarray(k,dtype=float)
    if s.ndim!=2 or s.shape[1]!=2 or k.shape!=(len(s),):raise ValueError('Expected paired A/U roots and A answer bank')
    tau=thresholds(s);commit=s[None,:,:]<tau[:,None,None]
    return commit[:,:,0]*k[None,:]+~commit[:,:,1],tau


def criterion_bound(scores,k,weights=None):
    p,tau=policy_matrix(scores,k)
    count=np.ones(len(k)) if weights is None else np.asarray(weights)
    values=p@count/(2*count.sum());i=int(np.argmax(values))
    return float(values[i]),float(tau[i])


def bootstrap_bound(scores,k,weights):
    p,_=policy_matrix(scores,k)
    return np.max(weights@p.T,axis=1)/(2*weights.sum(1))


def crossfit(scores,k,repeats=200,seed=20261009):
    s=np.asarray(scores);k=np.asarray(k,dtype=float);n=len(k);rng=np.random.default_rng(seed);values=[];taus=[]
    for _ in range(repeats):
        order=rng.permutation(n);folds=[order[:n//2],order[n//2:]];total=0;cuts=[]
        for train,test in [(folds[0],folds[1]),(folds[1],folds[0])]:
            _,cut=criterion_bound(s[train],k[train]);commit=s[test]<cut
            total+=np.sum(commit[:,0]*k[test]+~commit[:,1]);cuts.append('reject_all' if cut==-np.inf else 'accept_all' if cut==np.inf else cut)
        values.append(total/(2*n));taus.append(cuts)
    return {'mean':float(np.mean(values)),'split_p025_p975':np.quantile(values,[.025,.975]).tolist(),
            'min':float(min(values)),'max':float(max(values)),'repeats':repeats,'split_values':values,'thresholds':taus,
            'interval_kind':'Repeated-split dispersion, not a population confidence interval'}


def sdt(h,f,n):
    zh=norm.ppf((np.asarray(h)*n+.5)/(n+1));zf=norm.ppf((np.asarray(f)*n+.5)/(n+1))
    return zh-zf,-.5*(zh+zf)


def quadrants(dh,df):
    dh=np.asarray(dh);df=np.asarray(df)
    values={'NW':(dh>0)&(df<0),'NE':(dh>0)&(df>0),'SW':(dh<0)&(df<0),'SE':(dh<0)&(df>0),'axis_or_tie':(dh==0)|(df==0)}
    return {k:float(np.mean(v)) for k,v in values.items()}


def upper_hull(points):
    # Exact arm mixtures: concave upper boundary of the existing point convex hull.
    unique={}
    for x,y in points:unique[float(x)]=max(float(y),unique.get(float(x),-np.inf))
    out=[]
    for p in sorted(unique.items()):
        while len(out)>=2:
            a,b=out[-2:];cross=(b[0]-a[0])*(p[1]-b[1])-(b[1]-a[1])*(p[0]-b[0])
            if cross>=-1e-14:out.pop()
            else:break
        out.append(p)
    return out
