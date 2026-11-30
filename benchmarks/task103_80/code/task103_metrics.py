"""Masked metrics retaining source person aggregation and exact tau-b."""
import numpy as np
from dev_metrics import BINS,mask,moments
from scipy.stats import kendalltau
def window_stats(args):
    person,stage,trial,p,y,valid=args;valid=np.asarray(valid,bool)
    if not np.isfinite(p[valid]).all() or not np.isfinite(y[valid]).all():raise ValueError('Nonfinite scored value')
    p=np.where(valid,p,0);y=np.where(valid,y,0);tau=[];eligible=bad=constant=0
    for f in range(5):
        use=valid[:,f]
        if use.sum()<2:continue
        a,b=p[use,f],y[use,f]
        if np.ptp(b)==0:constant+=1;continue
        eligible+=1
        if np.ptp(a)==0:bad+=1;continue
        tau.append(float(kendalltau(b,a,variant='b').statistic))
    bins={name:moments(p,y,valid&mask(y,name)) for name in BINS}
    return person,stage,trial,bins,(float(np.mean(tau)) if eligible and len(tau)==eligible else None),eligible,bad,constant
