import numpy as np


def run_chain(init_lrho, proposal_lrhos, rng):
    """Independence-MH accept/reject over a recorded proposal stream.

    Returns (states, accepts): states[j] is the index into `proposal_lrhos`
    of the chain state after step j+1 (-1 means still at the init sequence).
    """
    cur_lrho = init_lrho
    cur_idx = -1
    states, accepts = [], []
    for j, l in enumerate(proposal_lrhos):
        acc = np.log(rng.random()) <= l - cur_lrho
        if acc:
            cur_idx, cur_lrho = j, l
        states.append(cur_idx)
        accepts.append(bool(acc))
    return np.array(states), np.array(accepts)


def chains_for_prompts(lrho_matrix, seed, init="sample", init_lrhos=None):
    """lrho_matrix: [P, R] per-prompt rollout lrho values.

    init="sample": rollout 0 is the chain init, rollouts 1..R-1 are proposals.
    init="custom": init_lrhos[p] is the init (e.g. greedy decode), rollouts
    1..R-1 are proposals (same stream as sample-init, for comparability).
    States use rollout indices; -1 refers to the init sequence.
    """
    P, R = lrho_matrix.shape
    states = np.zeros((P, R - 1), dtype=np.int64)
    accepts = np.zeros((P, R - 1), dtype=bool)
    for p in range(P):
        rng = np.random.default_rng([seed, p])
        if init == "sample":
            il = lrho_matrix[p, 0]
        else:
            il = init_lrhos[p]
        s, a = run_chain(il, lrho_matrix[p, 1:], rng)
        states[p] = np.where(s >= 0, s + 1, -1 if init == "custom" else 0)
        accepts[p] = a
    return states, accepts


def diagnostics(lrho_matrix, states, accepts):
    """Sampler health metrics from recorded streams (no model calls)."""
    P, R = lrho_matrix.shape
    l = lrho_matrix - lrho_matrix.max(axis=1, keepdims=True)
    w = np.exp(l)
    w /= w.sum(axis=1, keepdims=True)
    ess = 1.0 / (w ** 2).sum(axis=1)
    n_steps = states.shape[1]
    return dict(
        acceptance_per_step=accepts.mean(axis=0),
        acceptance_overall=float(accepts.mean()),
        ess_mean=float(ess.mean()),
        ess_median=float(np.median(ess)),
        ess_frac=float(ess.mean() / R),
        lrho_std_within_prompt=float(lrho_matrix.std(axis=1).mean()),
        never_accepted_frac=[float((~accepts[:, :n].any(axis=1)).mean())
                             for n in range(1, n_steps + 1)],
    )
