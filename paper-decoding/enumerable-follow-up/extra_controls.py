import json
import numpy as np
from run_comparison import E,HERE,save_json
from harness.regularised_objective import RatioRecursion
from scripts.llm_regularised_validate import exact
# Identical constituent policies: draw one policy, duplicate its probabilities;
# its normalized product and local product both equal that same policy.
rng=np.random.default_rng(771);V,T=3,3;off=[(V**i-1)//(V-1) for i in range(T+1)]
pi=rng.dirichlet(np.ones(V)*.5,size=off[T]);weights=np.array([.2,.3,.5]);logg=np.tensordot(weights,np.stack([np.log(pi)]*3),axes=(0,0))
logz=np.logaddexp.reduce(logg,axis=1);ids=np.arange(V**T);logq=np.zeros(len(ids));u=np.zeros(len(ids));pt=np.zeros(len(ids))
for t in range(T):
 node=off[t]+ids//V**(T-t);dig=ids//V**(T-t-1)%V
 pt+=logg[node,dig];u+=logz[node];logq+=logg[node,dig]-logz[node]
lZ=np.logaddexp.reduce(pt)
p=dict(q=np.exp(logq),lrho=u,logptilde=pt,logq=logq,logpstar=pt-lZ,S=len(ids))
curve,err=exact(p)
assert np.max(np.abs(curve))<1e-12
# Nonuniform masses with tied scores: exact scalar versus dense propagation.
u=np.array([-100.,-3.,-3.,0.]);q=np.array([.1,.2,.3,.4]);K=q[None,:]*np.exp(np.minimum(0,u[None,:]-u[:,None]));K[np.diag_indices(4)]+=1-K.sum(1)
mu=q.copy();rec=RatioRecursion(u,u,masses=q);errors=[]
for n in range(17):
 errors.append(float(np.max(np.abs(mu-q*np.exp(rec.queries())))))
 if n<16:mu=mu@K;rec.step()
assert max(errors)<1e-12
save_json(HERE/'results/extra-controls.json',dict(identical_policy_curve=curve.tolist(),identical_max_error=err,tied_nonuniform_dense_errors=errors))
print('Identical-policy and tied-score dense controls passed.')
