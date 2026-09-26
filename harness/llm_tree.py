"""Enumerable restricted-policy laws; no model calls or sampled output laws.

MH uses the sorted prefix/suffix propagation in experiment.py. SIR uses the
Laplace identity from scripts/exp58_he_enumerable.py, with adaptive quadrature
in log time, checked before any normalization of the numerical integral.
"""
import itertools
import numpy as np
from scipy.integrate import quad_vec


def logsumexp(x, axis=None):
    return np.logaddexp.reduce(x, axis=axis)


def enumerate_tree(tree, weight, top_k=8, horizon=4, dtype=np.float64):
    """Re-mask each adapter locally, including for every sensitivity target."""
    prefixes = [tuple(map(int, row[:depth])) for row, depth in
                zip(tree['prefix_tokens'], tree['depth'])]
    lookup = {prefix: i for i, prefix in enumerate(prefixes)}
    if len(lookup) != len(prefixes) or () not in lookup:
        raise ValueError('Duplicate or missing root prefix')
    eos = set(map(int, tree['eos_ids']))
    logits = np.asarray(tree['logits'][:, 1:, :top_k], dtype=dtype)
    restricted = logits - logsumexp(logits, axis=2)[:, :, None]
    retained = np.exp(logsumexp(logits, axis=2) -
                      np.asarray(tree['full_log_normalizers'][:, 1:], dtype=dtype))
    leaves, masses = [], []

    def visit(prefix, lq, lr, lpi):
        i = lookup[prefix]
        lp = restricted[i]
        score = dtype(weight) * lp[0] + dtype(1-weight) * lp[1]
        lz = logsumexp(score)
        masses.append((len(prefix), float(np.exp(lq)), *map(float, retained[i])))
        for rank in range(top_k):
            token = int(tree['allowed_tokens'][i, rank])
            child = prefix + (token,)
            state = (lq+score[rank]-lz, lr+lz, lpi+lp[:, rank])
            if token in eos or len(child) == horizon:
                leaves.append((*state, child))
            else:
                visit(child, *state)

    visit((), dtype(0), dtype(0), np.zeros(2, dtype=dtype))
    lq = np.asarray([x[0] for x in leaves], dtype=dtype)
    lr = np.asarray([x[1] for x in leaves], dtype=dtype)
    lpi = np.asarray([x[2] for x in leaves], dtype=dtype)
    lt = dtype(weight)*lpi[:, 0] + dtype(1-weight)*lpi[:, 1]
    identity = float(np.max(np.abs(lt-lq-lr)))
    lz = logsumexp(lt)
    q = np.exp(lq)
    p = np.exp(lt-lz)
    residual = max(abs(float(q.sum()-1)), abs(float(p.sum()-1)))
    if identity > 1e-10 or residual > 1e-10:
        raise ValueError(f'Tree probability audit failed: {identity}, {residual}')
    return dict(q=q/q.sum(), log_rho=lr, logp=lt-lz, logpi=lpi,
                logZ=float(lz), target_identity_error=identity,
                normalization_residual=residual, retained_mass=np.asarray(masses),
                leaf_tokens=[x[3] for x in leaves])


def mh_laws(q, log_rho, budgets):
    order = np.argsort(log_rho, kind='stable')
    q = np.asarray(q)[order]
    lr = np.asarray(log_rho)[order]
    pref = np.logaddexp.accumulate(np.log(q)+lr)
    below = np.r_[q.dtype.type(0), np.cumsum(q)[:-1]]
    accepted_below = np.exp(np.r_[q.dtype.type(-np.inf), pref[:-1]]-lr)
    reject = np.maximum(below-accepted_below, 0)
    mu = q.copy()
    inverse = np.argsort(order)
    laws, residuals = {}, []
    for m in range(1, max(budgets)+1):
        if m in budgets:
            laws[m] = mu[inverse].copy()
        if m == max(budgets):
            break
        suffix = np.logaddexp.accumulate((np.log(mu)-lr)[::-1])[::-1]
        incoming = np.cumsum(mu) + np.exp(lr+np.r_[suffix[1:], q.dtype.type(-np.inf)])
        mu = q*incoming+mu*reject
        residuals.append(abs(float(mu.sum()-1)))
        if residuals[-1] > 1e-10 or np.any(mu < 0):
            raise ValueError('MH propagation failed normalization')
        mu /= mu.sum()
    return laws, max(residuals, default=0.)


def sir_laws(q, log_rho, budgets, tolerance=1e-12):
    q = np.asarray(q)
    rho = np.exp(log_rho-logsumexp(np.log(q)+log_rho))
    counts = np.asarray([m for m in budgets if m > 1])
    laws = {1: q.copy()} if 1 in budgets else {}
    if not len(counts):
        return laws, dict(normalization_residual=0., quadrature_error=0., evaluations=0)
    lower = np.log(tolerance/(100*max(counts)))
    upper = np.log(80./float(rho.min()))

    def integrand(x):
        t = np.exp(q.dtype.type(x))
        exponential = np.exp(-t*rho)
        phi = np.dot(q, exponential)
        return (counts[:, None]*q[None, :]*rho[None, :]*t*exponential[None, :]
                *phi**(counts[:, None]-1))

    value, error, info = quad_vec(integrand, lower, upper,
        epsabs=tolerance, epsrel=tolerance,
        norm='2', limit=2000, full_output=True)
    residual = float(np.max(np.abs(value.sum(axis=1)-1)))
    estimated_l1_error = float(error)*np.sqrt(len(q)*len(counts))
    # QUADPACK-style roundoff termination can occur below the requested nominal
    # tolerance. It is admissible only within the declared 1e-10 resolution;
    # evaluate() independently checks tighter and extended-arithmetic laws/KLs.
    if info.status not in (0, 2) or residual > 1e-10 or estimated_l1_error > 1e-10 or np.any(value < 0):
        raise ValueError(f'SIR integration failed: {info.message}; residual {residual}')
    for m, row in zip(counts, value):
        laws[int(m)] = row/row.sum()
    return laws, dict(normalization_residual=residual, quadrature_error=float(error),
        estimated_l1_error=estimated_l1_error,
        requested_tolerance=tolerance, termination=info.message, roundoff_limited=info.status == 2,
        evaluations=int(info.neval), omitted_lower_mass_bound=float(max(counts)*np.exp(lower)),
        omitted_upper_mass_bound=float(np.dot(q, np.exp(-np.exp(upper)*rho))**min(counts)))


def kl(mu, logp, dtype=np.float64):
    mu, logp = np.asarray(mu, dtype=dtype), np.asarray(logp, dtype=dtype)
    positive = mu > 0
    return float(np.sum(mu[positive]*(np.log(mu[positive])-logp[positive]), dtype=dtype))


def certificate(q, log_rho, budgets, pools, seed):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(q), size=(pools, max(budgets)), p=np.asarray(q, dtype=float))
    sampled = np.asarray(log_rho, dtype=np.float64)[indices]
    out = {}
    for m in budgets:
        gaps = logsumexp(sampled[:, :m], axis=1)-np.log(m)-sampled[:, :m].mean(axis=1)
        if m == 1:
            gaps[:] = 0.
        out[m] = dict(mean=float(gaps.mean()), standard_error=float(gaps.std(ddof=1)/np.sqrt(pools)),
                      pools=pools, seed=int(seed))
    return out


def evaluate(tree, weight, top_k, horizon, budgets, pools, seed, tolerance=1e-12):
    prob = enumerate_tree(tree, weight, top_k, horizon)
    mh, mh_residual = mh_laws(prob['q'], prob['log_rho'], budgets)
    sir, integration = sir_laws(prob['q'], prob['log_rho'], budgets, tolerance)
    tight, tighter = sir_laws(prob['q'], prob['log_rho'], budgets, tolerance/10)
    extended = enumerate_tree(tree, weight, top_k, horizon, np.longdouble)
    mh_ext, _ = mh_laws(extended['q'], extended['log_rho'], budgets)
    sir_ext, _ = sir_laws(extended['q'], extended['log_rho'], budgets, tolerance/10)
    estimate = certificate(prob['q'], prob['log_rho'], budgets, pools, seed)
    dq = kl(prob['q'], prob['logp'])
    rows, stability, law_stability, objective_error = [], [], [], []
    for m in budgets:
        dh, ds = kl(mh[m], prob['logp']), kl(sir[m], prob['logp'])
        stability.extend([abs(ds-kl(tight[m], prob['logp'])),
                          abs(ds-kl(sir_ext[m], extended['logp'], np.longdouble)),
                          abs(dh-kl(mh_ext[m], extended['logp'], np.longdouble)),
                          abs(dq-kl(extended['q'], extended['logp'], np.longdouble))])
        law_stability.append(float(np.sum(np.abs(sir[m]-tight[m]))))
        for mu, divergence in [(mh[m], dh), (sir[m], ds)]:
            own_kl = [kl(mu, prob['logpi'][:, i]) for i in range(2)]
            direct = -weight*own_kl[0]-(1-weight)*own_kl[1]
            objective_error.append(abs(direct-(prob['logZ']-divergence)))
        if dh < -1e-10 or ds < dh-1e-10 or ds > dq+1e-10:
            raise ValueError(f'KL theorem ordering violated: {dq}, {dh}, {ds}')
        c = estimate[m]
        if c['mean'] > min(dq-dh, dq-ds)+8*c['standard_error']+1e-10:
            raise ValueError('Expected certificate exceeds gain by >8 Monte Carlo SE')
        rows.append(dict(M=m, baseline_kl=dq, mh_kl=dh, sir_kl=ds,
            mh_gain=dq-dh, sir_gain=dq-ds, objective_gap=ds-dh,
            expected_certificate=c['mean'], certificate_mc_se=c['standard_error'],
            unresolved_gap=abs(ds-dh) <= 1e-10))
    worst = max(stability+objective_error+law_stability)
    if worst > 1e-10:
        raise ValueError(f'Precision sensitivity failed: {worst}')
    masses = prob['retained_mass']
    retained = []
    for depth in range(horizon):
        values = masses[masses[:, 0] == depth]
        if not len(values):
            continue
        for column, name in [(2, 'accuracy'), (3, 'brevity')]:
            retained.append(dict(depth=depth, policy=name, prefixes=len(values),
                quantiles=np.quantile(values[:, column], [0,.25,.5,.75,1]).tolist(),
                proposal_reach_mass=float(values[:, 1].sum()),
                proposal_weighted_mean=float(np.average(values[:, column], weights=values[:, 1]))))
    return dict(weight=weight, top_k=top_k, horizon=horizon, leaves=len(prob['q']),
        rows=rows, retained_mass=retained,
        validation=dict(target_identity_error=prob['target_identity_error'],
            normalization_residual=max(prob['normalization_residual'], mh_residual,
                                       integration['normalization_residual'], tighter['normalization_residual']),
            maximum_kl_precision_change=max(stability), maximum_law_l1_change=max(law_stability),
            objective_identity_error=max(objective_error), reporting_resolution_nats=1e-10,
            longdouble_mantissa_bits=int(np.finfo(np.longdouble).nmant),
            quadrature=integration, tighter_quadrature=tighter),
        certificate=dict(pools=pools, seed=int(seed), uncertainty='Monte Carlo standard error; not a certified lower bound'))


def direct_sir(q, log_rho, budget):
    """Tiny-support validation only; production never enumerates candidate pools."""
    if len(q)**budget > 100000:
        raise ValueError('Direct validation restricted to tiny supports')
    law = np.zeros(len(q))
    for pool in itertools.product(range(len(q)), repeat=budget):
        indices = np.asarray(pool)
        log_weights = log_rho[indices]
        weights = np.exp(log_weights-logsumexp(log_weights))
        np.add.at(law, indices, np.prod(q[indices])*weights)
    return law
