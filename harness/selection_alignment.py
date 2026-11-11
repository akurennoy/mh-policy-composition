import numpy as np
from harness.paired_objective import selection_probabilities


def _pools(log_rho):
    log_rho = np.asarray(log_rho, dtype=float)
    if log_rho.ndim != 2 or not np.all(np.isfinite(log_rho)):
        raise ValueError('Finite (n_pools, M) log_rho required')
    return log_rho


def _matching(log_rho, array, name):
    array = np.asarray(array)
    if array.shape != log_rho.shape:
        raise ValueError(f'{name} shape {array.shape} != log_rho shape {log_rho.shape}')
    return array


def pool_shifts(log_rho, values):
    log_rho = _pools(log_rho)
    mh = selection_probabilities(log_rho, 'mh')
    sir = selection_probabilities(log_rho, 'sir')
    # Exact zeros: equal-weight pools get a^H = a^S, and centring the metric makes pure pools 0.
    equal = np.ptp(log_rho, axis=1) == 0
    mh[equal] = sir[equal]
    diff = mh - sir
    out = {'selection_tv': 0.5 * np.abs(diff).sum(axis=1)}
    for name, raw in values.items():
        metric = _matching(log_rho, raw, name).astype(float)
        out[name] = (diff * (metric - metric[:, :1])).sum(axis=1)
        out[f'mh_{name}'] = (mh * metric).sum(axis=1)
        out[f'sir_{name}'] = (sir * metric).sum(axis=1)
    return out


def pool_classes(correct):
    correct = np.asarray(correct).astype(bool)
    if correct.ndim != 2:
        raise ValueError('(n_pools, M) correct required')
    return (correct.any(axis=1).astype(np.int8) + correct.all(axis=1).astype(np.int8))


def within_pool_score_gap(log_rho, correct):
    log_rho = _pools(log_rho)
    correct = _matching(log_rho, correct, 'correct').astype(bool)
    n_pos = correct.sum(axis=1)
    n_neg = correct.shape[1] - n_pos
    pos = np.where(correct, log_rho, 0.0).sum(axis=1)
    neg = np.where(correct, 0.0, log_rho).sum(axis=1)
    mixed = (n_pos > 0) & (n_neg > 0)
    gap = np.full(len(log_rho), np.nan)
    gap[mixed] = pos[mixed] / n_pos[mixed] - neg[mixed] / n_neg[mixed]
    return gap


def length_strata(length, n_strata=3):
    length = np.asarray(length, dtype=float)
    if length.ndim != 2:
        raise ValueError('(n_pools, M) length required')
    median = np.median(length, axis=1)
    cuts = np.quantile(median, np.arange(1, n_strata) / n_strata)
    return np.digitize(median, cuts).astype(int)
