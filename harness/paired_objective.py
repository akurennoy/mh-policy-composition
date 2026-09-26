"""Priority-integrated MH / proportional SIR, on shared iid proposal pools."""
import numpy as np
from harness.regularised_objective import RatioRecursion


def selection_probabilities(u, method):
    u=np.asarray(u,dtype=float)
    if u.ndim!=2 or not np.all(np.isfinite(u)):raise ValueError('Finite tagged pools required')
    r=np.exp(u-u.max(axis=1,keepdims=True))
    if method=='sir':return r/r.sum(axis=1,keepdims=True)
    if method!='mh':raise ValueError(method)
    # Degree M-1 polynomial; ceil(M/2) Gauss-Legendre nodes integrate exactly.
    nodes,weights=np.polynomial.legendre.leggauss((u.shape[1]+1)//2)
    t=(nodes+1)/2; weights=weights/2
    factors=1-r[:,:,None]*t
    probs=r*np.sum(np.prod(factors,axis=1)[:,None,:]/factors*weights,axis=2)
    if not np.allclose(probs.sum(1),1,atol=2e-12):raise ArithmeticError('Priority integration failed')
    return probs


def paired_contributions(fit,blocks,n):
    """Return blockwise [MH, SIR, MH-SIR] using independent fitted densities."""
    fit=np.asarray(fit,dtype=float); u=np.asarray(blocks,dtype=float)[:,:n+1]
    if n==0:return np.zeros((len(u),3))
    rec=RatioRecursion(fit,u)
    for _ in range(n):rec.step()
    logmh=rec.queries()
    count=len(fit)//n
    if count<1:raise ValueError('Insufficient independent fitting competitors')
    sums=np.logaddexp.reduce(fit[:count*n].reshape(count,n),axis=1)
    terms=-np.logaddexp(0,sums[None,:]-u.ravel()[:,None])
    logsir=(np.log(n+1)+np.logaddexp.reduce(terms,axis=1)-np.log(count)).reshape(u.shape)
    baseline=u.mean(1)  # Integrate the uniform initial tag too; cancels in contrast.
    mh=(selection_probabilities(u,'mh')*(u-logmh)).sum(1)-baseline
    sir=(selection_probabilities(u,'sir')*(u-logsir)).sum(1)-baseline
    return np.column_stack([mh,sir,mh-sir])
