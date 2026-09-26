"""Independent-fitting-pool estimate of the ordinary SIR marginal objective."""
import numpy as np


def sir_contributions(fit_u, proposals, iterations):
    """Rao–Blackwellize the selected candidate; do not use pool selection entropy.

    f_M(u)=M E[sigmoid(u-log(sum_{j=1}^{M-1} exp(U_j)))].
    Fit this expectation on disjoint groups of independent fitting draws.
    Log f is a plug-in estimate, so finite fitting bias remains.
    """
    fit = np.asarray(fit_u, dtype=float)
    blocks = np.asarray(proposals, dtype=float)
    if fit.ndim != 1 or blocks.ndim != 2 or not np.all(np.isfinite(fit)) or not np.all(np.isfinite(blocks)):
        raise ValueError('Expected finite fitting draws and proposal blocks')
    output = np.zeros((len(blocks), len(iterations)))
    for j, n in enumerate(iterations):
        if n < 0 or n >= blocks.shape[1] or n > len(fit):
            raise ValueError('Unsupported proposal budget')
        if n == 0:
            continue
        groups = len(fit)//n
        competitor_sum = np.logaddexp.reduce(fit[:groups*n].reshape(groups, n), axis=1)
        u = blocks[:, :n+1]
        log_terms = -np.logaddexp(0, competitor_sum[None, :] - u.ravel()[:, None])
        logf = (np.log(n+1) + np.logaddexp.reduce(log_terms, axis=1) - np.log(groups)).reshape(u.shape)
        log_select = u - np.logaddexp.reduce(u, axis=1)[:, None]
        output[:, j] = (np.exp(log_select)*(u-logf)).sum(axis=1) - blocks[:, 0]
    return output
