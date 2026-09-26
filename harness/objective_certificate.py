"""Section 5.3 rollout certificate, in normalized objective units Delta J/beta."""
import numpy as np

# Fixed before certificate computation; never optimize these on observed gaps.
CERTIFICATE_CAP = 10.0
CERTIFICATE_ALPHA = 0.05


def pool_gaps(log_weights):
    u = np.asarray(log_weights, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] < 1 or not np.all(np.isfinite(u)):
        raise ValueError('Expected finite independent proposal groups [groups, M]')
    # Center first: invariant to the unknown target normalizer and large offsets.
    centered = u - u.max(axis=1, keepdims=True)
    return np.logaddexp.reduce(centered, axis=1) - np.log(u.shape[1]) - centered.mean(axis=1)


def certificate_curve(blocks, cap=CERTIFICATE_CAP, alpha=CERTIFICATE_ALPHA):
    """Equal numbers of independent groups for each fixed pilot prompt.

    Hoeffding also applies to independent non-identically distributed groups;
    this bounds the equal-weight average over these fixed prompts, not a new
    prompt population. Union bound covers all nonzero recorded MH budgets.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    if blocks.ndim != 3 or blocks.shape[2] < 2 or cap <= 0 or not 0 < alpha < 1:
        raise ValueError('Expected [prompts, independent groups, proposals] and valid cap/alpha')
    flat = blocks.reshape(-1, blocks.shape[-1])
    comparisons = flat.shape[1] - 1
    penalty = cap * np.sqrt(np.log(comparisons / alpha) / (2 * len(flat)))
    rows = []
    for n in range(flat.shape[1]):
        g = pool_gaps(flat[:, :n+1])
        clipped = np.minimum(g, cap)
        rows.append(dict(iteration=n, pool_size=n+1, groups=len(flat),
                         mean=float(g.mean()), clipped_mean=float(clipped.mean()),
                         clipped_fraction=float(np.mean(g > cap)),
                         lower=float(max(0, clipped.mean()-penalty)) if n else 0.0))
    return dict(rows=rows, cap=cap, alpha=alpha, comparisons=comparisons,
                hoeffding_penalty=float(penalty), units='Delta J / beta (nats)',
                scope='Simultaneous over recorded MH budgets, conditional on fixed pilot prompts and checkpoints; not a population-prompt bound',
                design='Cap 10 nats and familywise alpha .05 fixed before computing certificates on existing exploratory pilot records; no cap tuning',
                formula='G_M = logmeanexp(log_rho[1:M]) - mean(log_rho[1:M]); M=n+1')
