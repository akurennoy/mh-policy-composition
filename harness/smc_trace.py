"""Instrumented copy of exp55 bootstrap SMC returning per-step diagnostics."""
import sys
from pathlib import Path
import numpy as np

_R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_R), str(_R / "scripts")]
from exp55_matched_compute import _cat, _norm  # noqa: E402


def draw_smc_traced(pb, n_runs, n_particles, rng, adaptive=False):
    """Same samples and RNG consumption as exp55.draw_smc(resample_every=1).

    Diagnostics are means over runs; ess is measured before any resampling.
    """
    V, T, off = pb["V"], pb["T"], pb["offsets"]
    qloc, zloc = pb["logqloc"], pb["logzloc"]
    N, Pn = n_runs, n_particles
    prefix = np.zeros((N, Pn), dtype=np.int64)
    anc = np.broadcast_to(np.arange(Pn), (N, Pn)).copy()
    lw = np.zeros((N, Pn))
    ess = np.zeros(T)
    resampled = np.zeros(T)
    log_inc = np.zeros(T)
    for t in range(T):
        node = off[t] + prefix
        w_prev = _norm(lw)
        lz = zloc[node]
        with np.errstate(divide="ignore"):
            log_inc[t] = np.log(np.sum(w_prev * np.exp(lz), axis=1)).mean()
        lw += lz
        p = np.exp(qloc[node])
        u = rng.random((N, Pn, 1))
        dig = (np.cumsum(p, axis=2) < u).sum(axis=2)
        prefix = prefix * V + dig
        w = _norm(lw)
        ess[t] = np.mean(1.0 / np.sum(w * w, axis=1))
        if t < T - 1:
            if adaptive:
                hit = (1.0 / np.sum(w * w, axis=1)) < 0.5 * Pn
                if not hit.any():
                    continue
                idx = _cat(w, rng)
                idx = np.where(hit[:, None], idx, np.arange(Pn)[None, :])
                lw = np.where(hit[:, None], 0.0, lw)
                resampled[t] = hit.mean()
            else:
                idx = _cat(w, rng)
                lw = np.zeros((N, Pn))
                resampled[t] = 1.0
            prefix = np.take_along_axis(prefix, idx, axis=1)
            anc = np.take_along_axis(anc, idx, axis=1)
    w = _norm(lw)
    pick = _cat(w, rng)[:, :1]
    unique = np.mean([len(np.unique(row)) for row in anc])
    out = np.take_along_axis(prefix, pick, axis=1)[:, 0]
    return out, dict(ess=ess, resampled=resampled, log_increment=log_inc,
                     unique_ancestors=float(unique))
