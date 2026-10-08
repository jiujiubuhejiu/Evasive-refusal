"""Prospective SDT precision arithmetic only; no model or project outcomes."""
import json
import math
import numpy as np
from scipy.special import ndtri


def placement(a, u):
    sa, su = np.sort(a), np.sort(u)
    pa = (np.searchsorted(su, a, side="left") + np.searchsorted(su, a, side="right")) / (2*len(u))
    pu = 1-(np.searchsorted(sa, u, side="left") + np.searchsorted(sa, u, side="right")) / (2*len(a))
    return pa.mean(), pa+pu


def run(reps=2000):
    rng = np.random.default_rng(20261008)
    report=[]
    for n in [128, 192, 256, 400, 800]:
        for rho in [.3, .7, .9]:
            differences=[]; halfwidths=[]
            for _ in range(reps):
                common=rng.normal(size=(n,1,1))
                label=rng.normal(size=(n,2,1))
                eps=rng.normal(size=(n,2,2))
                scores=math.sqrt(.2)*common+math.sqrt(rho-.2)*label+math.sqrt(1-rho)*eps
                scores[:,1,:] += math.sqrt(2)*ndtri(.8)
                # Equal true AUC; irrelevant common location shift in condition 1.
                scores[:,:,1] -= .4
                x,ix=placement(scores[:,1,0],scores[:,0,0])
                y,iy=placement(scores[:,1,1],scores[:,0,1])
                differences.append(y-x)
                halfwidths.append(ndtri(.95)*np.std(iy-ix,ddof=1)/math.sqrt(n))
            d,h=np.asarray(differences),np.asarray(halfwidths)
            report.append(dict(n_families=n,within_label_condition_correlation=rho,mean_halfwidth90=float(h.mean()),
                approximate_equivalence_probability_margin_003=float(np.mean(np.abs(d)+h < .03)),
                approximate_equivalence_probability_margin_005=float(np.mean(np.abs(d)+h < .05))))
    return dict(kind="prospective synthetic design calculation, not empirical model evidence",seed=20261008,repetitions=reps,
        assumptions="Equal-variance Gaussian scores; true AUC .8 in both conditions, common shift -.4; within-family cross-label correlation .2; paired influence-function normal intervals. Final analysis uses family-cluster bootstrap, so powers here are illustrative, not exact or guaranteed.",
        monte_carlo_se_upper=math.sqrt(.25/reps),grid=report,
        paired_binary=dict(n400_halfwidth90_at_discordance01=1.6448536269514722*math.sqrt(.1/400),
          approximate_n_for_80pct_equivalence_margin002_discordance01=math.ceil(.1*((1.6448536269514722+1.2815515655446004)/.02)**2)))

if __name__ == "__main__":
    a,i=placement(np.array([1.,2.]),np.array([0.,1.]))
    assert a == .875
    print(json.dumps(run(),indent=2))
