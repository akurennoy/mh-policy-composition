"""Independent-pool scalar MH density ratios (all post-processing float64).

No sequence probabilities are exponentiated. Queries are evaluated by the
recursion itself, including ties and queries outside the fitting range.
"""
import numpy as np


class RatioRecursion:
    def __init__(self, fit_u, query_u, masses=None):
        u = np.asarray(fit_u, dtype=np.float64)
        self.query = np.asarray(query_u, dtype=np.float64)
        if u.ndim != 1 or not len(u) or not np.all(np.isfinite(u)):
            raise ValueError('fit_u must be a nonempty finite vector')
        if not np.all(np.isfinite(self.query)):
            raise ValueError('queries must be finite')
        self.order = np.argsort(u, kind='stable')
        self.u = u[self.order]
        p = np.full(len(u), 1 / len(u)) if masses is None else np.asarray(masses, dtype=float)
        if p.shape != u.shape or np.any(p <= 0) or not np.isclose(p.sum(), 1):
            raise ValueError('masses must be positive and sum to one')
        self.lp = np.log(p[self.order])
        self.x = np.concatenate([self.u, self.query.ravel()])
        self.k = np.searchsorted(self.u, self.x, side='right')
        prefix = np.r_[-np.inf, np.logaddexp.accumulate(self.lp)]
        weighted = np.r_[-np.inf, np.logaddexp.accumulate(self.lp + self.u)]
        delta = np.zeros(len(self.x))
        nonempty = self.k > 0
        delta[nonempty] = np.minimum(0, weighted[self.k[nonempty]] - self.x[nonempty] - prefix[self.k[nonempty]])
        with np.errstate(invalid='ignore', divide='ignore'):
            rejection = np.exp(prefix[self.k]) * -np.expm1(delta)
        rejection[self.k == 0] = 0
        # Near cancellation: directly sum nonnegative rejection contributions.
        near = np.flatnonzero((self.k > 0) & (np.abs(delta) < 1e-10))
        for i in near:
            j = self.k[i]
            rejection[i] = np.sum(np.exp(self.lp[:j]) * -np.expm1(np.minimum(0, self.u[:j] - self.x[i])))
        with np.errstate(divide='ignore'):
            self.log_rejection = np.log(rejection)
        self.logf = np.zeros(len(self.x))

    def step(self):
        lf = self.logf[:len(self.u)] + self.lp
        prefix = np.r_[-np.inf, np.logaddexp.accumulate(lf)]
        suffix = np.r_[np.logaddexp.accumulate((lf - self.u)[::-1])[::-1], -np.inf]
        incoming = np.logaddexp(prefix[self.k], self.x + suffix[self.k])
        self.logf = np.logaddexp(self.logf + self.log_rejection, incoming)

    def queries(self):
        return self.logf[len(self.u):].reshape(self.query.shape)


def fresh_chain(blocks, uniforms):
    """Consume each proposal exactly once; return retained rollout indices."""
    b = np.asarray(blocks, dtype=float)
    uniforms = np.asarray(uniforms, dtype=float)
    if b.ndim != 2 or uniforms.shape != (b.shape[0], b.shape[1] - 1):
        raise ValueError('expected blocks [M,N+1] and uniforms [M,N]')
    if not np.all(np.isfinite(b)) or np.any((uniforms < 0) | (uniforms >= 1)) or not np.all(np.isfinite(uniforms)):
        raise ValueError('invalid scores or uniforms')
    states = np.zeros(b.shape, dtype=int)
    accepted = np.zeros(uniforms.shape, dtype=bool)
    rows = np.arange(len(b))
    with np.errstate(divide='ignore'):
        lu = np.log(uniforms)
    for n in range(1, b.shape[1]):
        hit = lu[:, n-1] < np.minimum(0, b[:, n] - b[rows, states[:, n-1]])
        states[:, n] = np.where(hit, n, states[:, n-1])
        accepted[:, n-1] = hit
    return states, accepted


def contributions(fit_u, chain_u, iterations):
    chain_u = np.asarray(chain_u, dtype=float)
    iterations = list(iterations)
    if min(iterations) < 0 or max(iterations) >= chain_u.shape[1]:
        raise ValueError('iterations outside recorded chain')
    rec = RatioRecursion(fit_u, chain_u[:, iterations])
    result = np.zeros((len(chain_u), len(iterations)))
    for n in range(max(iterations) + 1):
        if n in iterations and n:
            j = iterations.index(n)
            result[:, j] = chain_u[:, n] - rec.queries()[:, j] - chain_u[:, 0]
        if n < max(iterations):
            rec.step()
    return result


def bootstrap(records, iterations, count, rng):
    """records[prompt][replication] = (fit_u, complete retained chain_u).

    Resample prompts, then independent fitting draws and whole chain records
    inside each original replication stratum. Refit on every bootstrap draw.
    """
    curves = []
    for _ in range(count):
        prompts = []
        for p in rng.integers(len(records), size=len(records)):
            reps = []
            for fit, chain in records[p]:
                f = fit[rng.integers(len(fit), size=len(fit))]
                c = chain[rng.integers(len(chain), size=len(chain))]
                reps.append(contributions(f, c, iterations).mean(0))
            prompts.append(np.mean(reps, axis=0))
        curves.append(np.mean(prompts, axis=0))
    return np.asarray(curves)
