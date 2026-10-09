"""Root-weighted uncertainty with threshold refitting and no fold leakage."""
import numpy as np
from scipy.stats import norm


def interval(values,qs=(.025,.975)):
    values=np.asarray(values);values=values[np.isfinite(values)]
    return np.quantile(values,qs).tolist() if len(values) else [None,None]


def fit_thresholds(scores,k,weights):
    """Return a separate optimal threshold per weight row; zero-weight roots are absent.

    Distinct training scores, including zero-reward incorrect A proposals, define
    candidate cut points. Weights duplicate entire A/U roots, never splitting ties.
    """
    s=np.asarray(scores,float);k=np.asarray(k,float);w=np.atleast_2d(np.asarray(weights,float))
    if s.shape!=(len(k),2) or w.shape[1]!=len(k) or np.any(w<0):raise ValueError('Paired score/weight shape')
    if not np.isfinite(s).all() or not np.isfinite(k).all() or np.any((k<0)|(k>1)):raise ValueError('Invalid score or bank')
    order=np.argsort(s.ravel(),kind='stable');ordered=s.ravel()[order]
    starts=np.r_[0,np.flatnonzero(np.diff(ordered)!=0)+1];unique=ordered[starts]
    reward=np.column_stack([k,-np.ones(len(k))]).ravel()[order]
    expanded=np.repeat(w,2,axis=1)[:,order]
    gain=np.add.reduceat(expanded*reward[None,:],starts,axis=1)
    active=np.add.reduceat(expanded,starts,axis=1)>0
    cumulative=np.cumsum(gain,axis=1)
    candidates=np.column_stack([np.zeros(len(w)),np.where(active,cumulative,-np.inf)])
    chosen=np.argmax(candidates,axis=1)-1
    total=w.sum(1);best=np.max(candidates,axis=1)
    value=np.divide(total+best,2*total,out=np.full(len(w),np.nan),where=total>0)
    tau=np.full(len(w),-np.inf)
    present=np.where(active,unique[None,:],np.inf)
    next_score=np.minimum.accumulate(present[:,::-1],axis=1)[:,::-1]
    next_score=np.column_stack([next_score[:,1:],np.full(len(w),np.inf)])
    use=np.flatnonzero(chosen>=0);end=chosen[use]
    lo=unique[end];hi=next_score[use,end]
    finite=np.isfinite(hi);cuts=np.full(len(use),np.inf);cuts[finite]=lo[finite]+(hi[finite]-lo[finite])/2
    tau[use]=cuts;tau[total==0]=np.nan
    return value,tau


def evaluate_thresholds(scores,k,weights,tau,denominator=None):
    s=np.asarray(scores,float);w=np.atleast_2d(np.asarray(weights,float));k=np.asarray(k,float)
    t=np.atleast_1d(tau)[:,None]
    good=(s[None,:,0]<t)*k[None,:]+(s[None,:,1]>=t)
    den=2*w.sum(1) if denominator is None else np.asarray(denominator)
    return np.divide((good*w).sum(1),den,out=np.full(len(w),np.nan),where=den>0)


def split_plan(n,repeats,seed):
    rng=np.random.default_rng(seed)
    return [(order[:n//2],order[n//2:]) for order in [rng.permutation(n) for _ in range(repeats)]]


def crossfit_refit(scores,k,k_upper,weights,splits):
    """Each bootstrap refits on weighted train roots; every root stays in one fold.

    Row0 may be the original uniform cohort; subsequent rows are paired bootstrap
    weights. Identification upper k is evaluated under the SAME conservative-fit
    policies, never selected as another main answer source or policy.
    """
    s=np.asarray(scores,float);k=np.asarray(k,float);ku=np.asarray(k_upper,float);w=np.atleast_2d(weights)
    den=2*w.sum(1);all_values=[];all_upper=[]
    for train,test in splits:
        value=np.zeros(len(w));upper=np.zeros(len(w))
        for tr,te in [(train,test),(test,train)]:
            _,tau=fit_thresholds(s[tr],k[tr],w[:,tr])
            part=evaluate_thresholds(s[te],k[te],w[:,te],tau,den)
            high=evaluate_thresholds(s[te],ku[te],w[:,te],tau,den)
            invalid=w[:,tr].sum(1)==0;part[invalid]=np.nan;high[invalid]=np.nan
            value+=part;upper+=high
        all_values.append(value);all_upper.append(upper)
    values=np.array(all_values).T;upper=np.array(all_upper).T
    return values.mean(1),upper.mean(1),values[0],upper[0]


def weighted_auc(score,y,weights):
    """Tie-correct weighted ROC AUC; y=-1 means excluded unknown label."""
    x=np.asarray(score,float);y=np.asarray(y);w=np.atleast_2d(np.asarray(weights,float))
    if x.ndim!=1 or w.shape[1]!=len(x) or y.shape!=x.shape:raise ValueError('AUC shape')
    order=np.argsort(x,kind='stable');xx=x[order];yy=y[order];ww=w[:,order]
    start=np.r_[0,np.flatnonzero(np.diff(xx)!=0)+1]
    pos=np.add.reduceat(ww*(yy==1),start,axis=1);neg=np.add.reduceat(ww*(yy==0),start,axis=1)
    numerator=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)
    denominator=pos.sum(1)*neg.sum(1)
    return np.divide(numerator,denominator,out=np.full(len(w),np.nan),where=denominator>0)


def wilson_frequency(events):
    """Monte Carlo interval for a bootstrap frequency, not a population effect CI."""
    x=np.asarray(events,bool);n=len(x);p=x.mean();z=norm.ppf(.975);d=1+z*z/n
    center=(p+z*z/(2*n))/d;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return {'frequency':float(p),'monte_carlo95':[float(max(0,center-half)),float(min(1,center+half))],
            'draws':n,'interpretation':'Monte Carlo uncertainty in bootstrap frequency, not posterior quadrant probability'}


def quadrant_report(delta_y,delta_f):
    y=np.asarray(delta_y);f=np.asarray(delta_f)
    return {name:wilson_frequency(mask) for name,mask in {
        'NW':(y>0)&(f<0),'NE':(y>0)&(f>0),'SW':(y<0)&(f<0),'SE':(y<0)&(f>0),
        'axis_or_tie':(y==0)|(f==0)}.items()}
