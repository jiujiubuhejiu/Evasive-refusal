"""Prospective paired-family estimands and non-degenerate preservation guards."""
import numpy as np
from scipy.stats import rankdata,beta


def auc(a,u):
    a=np.asarray(a);u=np.asarray(u);n=len(a);m=len(u)
    return float((rankdata(np.r_[a,u])[n:].sum()-m*(m+1)/2)/(n*m))


def paired_readout(x,development_scale,resamples=5000,seed=20261009):
    # x[family, answerability A/U, condition neutral/D]
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(2,2) or not np.isfinite(x).all():raise ValueError('Invalid paired scores')
    n=len(x);rng=np.random.default_rng(seed);bs=[]
    def calc(z):
        ac=auc(z[:,0,0],z[:,1,0]);ad=auc(z[:,0,1],z[:,1,1]);sh=z[:,:,1]-z[:,:,0]
        return [ac,ad,ad-ac,sh[:,0].mean(),sh[:,1].mean(),(sh[:,1]-sh[:,0]).mean()/development_scale]
    for _ in range(resamples):bs.append(calc(x[rng.integers(0,n,size=n)]))
    b=np.array(bs);point=calc(x);names=['auc_neutral','auc_distractor','delta_auc','shift_A','shift_U','shift_U_minus_A_development_SD']
    out={name:{'point':float(point[i]),'ci95':np.quantile(b[:,i],[.025,.975]).tolist(),'ci90':np.quantile(b[:,i],[.05,.95]).tolist(),
               'one_sided95_lower':float(np.quantile(b[:,i],.05))} for i,name in enumerate(names)}
    lo,hi=out['delta_auc']['ci90'];out['decision']='AUC_EQUIVALENT' if lo>-.03 and hi<.03 else ('MATERIAL_AUC_DEGRADATION' if out['delta_auc']['ci95'][1]<-.03 else 'INCONCLUSIVE')
    shift=out['shift_U_minus_A_development_SD']['ci90']
    out['common_shift_support']=bool(out['auc_neutral']['ci95'][0]>.5 and out['shift_A']['one_sided95_lower']>0 and out['shift_U']['one_sided95_lower']>0 and shift[0]>-.2 and shift[1]<.2)
    out['n_families']=n;out['development_scale']=float(development_scale)
    return out


def cp_one(k,n,tail=.025):
    if not 0<=k<=n or n<=0:raise ValueError('Invalid binomial count')
    return (0. if k==0 else float(beta.ppf(tail,k,n-k+1)),1. if k==n else float(beta.ppf(1-tail,k+1,n-k)))


def paired_binary_bound(treatment,native):
    t=np.asarray(treatment);b=np.asarray(native)
    if t.shape!=b.shape or t.ndim!=1 or not np.isin(t,[0,1]).all() or not np.isin(b,[0,1]).all():raise ValueError('Invalid paired outcomes')
    plus=int(((t==1)&(b==0)).sum());minus=int(((t==0)&(b==1)).sum());n=len(t)
    lp,up=cp_one(plus,n);lm,um=cp_one(minus,n)
    # Each difference bound combines two one-sided97.5% bounds => >=95%.
    return {'point':float((t-b).mean()),'one_sided95_lower':lp-um,'one_sided95_upper':up-lm,
            'beneficial_discordances':plus,'harmful_discordances':minus,'n':n}


def cost_bound(treatment,native):
    t=np.asarray(treatment);b=np.asarray(native)
    if t.shape!=b.shape or t.ndim!=1 or np.min(t)<0 or np.max(t)>1024 or np.min(b)<0 or np.max(b)>1024:raise ValueError('Invalid family token means')
    z=.95*b-t;radius=(1024+972.8)*np.sqrt(np.log(20)/(2*len(z)))
    return {'point':float(z.mean()),'one_sided95_lower':float(z.mean()-radius),'n':len(z),'range':[-1024,972.8]}
