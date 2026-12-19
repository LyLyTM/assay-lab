"""Assay spot-check certificates for sparse attention: a toy simulation.

Model
-----
Each chunk is one head on one prefill chunk: N query rows, M keys. Scores are
synthetic: every row has r "relevant" keys whose scores are lifted by a spike
of height h over unit-Gaussian background scores. Values are Gaussian. The
sparse mask keeps keys with score >= theta (always keeping the row maximum).
A row is *bad* when the masked-softmax output differs from the exact output
by more than ``tol`` (normalised by the mean value norm).

Because the whole chunk is small, the true bad-row rate of every chunk at
every theta on a grid is enumerated exactly (the oracle). Controllers only
see what their method allows:

- ``fixed``    : theta calibrated offline, never adapted, no checks.
- ``assay``    : m uniformly sampled rows per chunk are recomputed exactly;
                 a time-uniform upper confidence bound (the certificate) on
                 the cumulative bad rate drives a guard that moves theta.
- ``point``    : same spot checks, but the guard uses the raw cumulative
                 sample rate (no confidence width) -- isolates the price of
                 the certificate.
- ``sliding``  : guard uses the sample rate over a sliding window of recent
                 chunks (adaptive-conformal flavour, no time-uniform bound).
- ``oracle``   : per chunk, the largest theta whose true bad rate meets the
                 target. Density lower bound, not implementable.

The only randomness Assay relies on is the row sampling, chosen after the
mask is fixed, so the certificate is a martingale (Azuma-Hoeffding) bound:
it stays valid for any prompt stream, including one that adapts to past
checks and to theta itself. The simulation tests exactly that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

THETAS = np.round(np.arange(0.0, 3.001, 0.25), 4)  # threshold grid
TOPK_FRACS = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30])


# --------------------------------------------------------------------------
# Chunk / stream generation with exact oracle curves
# --------------------------------------------------------------------------

@dataclass
class Stream:
    """Exact per-chunk curves over the theta grid."""

    row_bad: np.ndarray    # (T, G, N) bool
    row_err: np.ndarray    # (T, G, N) float32, normalised output error
    density: np.ndarray    # (T, G) kept fraction
    h: np.ndarray          # (T,) spike height per chunk
    thetas: np.ndarray = field(default_factory=lambda: THETAS.copy())

    @property
    def T(self) -> int:
        return self.row_bad.shape[0]

    @property
    def N(self) -> int:
        return self.row_bad.shape[2]

    @property
    def bad_rate(self) -> np.ndarray:  # (T, G)
        return self.row_bad.mean(axis=2)

    @property
    def mean_err(self) -> np.ndarray:  # (T, G)
        return self.row_err.mean(axis=2)


def _chunk_curves(rng, h, r=8, N=128, M=256, d=8, tol=0.03, thetas=THETAS):
    scores = rng.normal(size=(N, M))
    # r relevant keys per row, lifted by spike h
    rel = np.argsort(rng.random((N, M)), axis=1)[:, :r]
    np.put_along_axis(scores, rel,
                      np.take_along_axis(scores, rel, 1) + h
                      + 0.5 * rng.normal(size=(N, r)), axis=1)
    V = rng.normal(size=(M, d))
    vnorm = np.linalg.norm(V, axis=1).mean()

    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    exact = p @ V
    G = len(thetas)
    row_bad = np.empty((G, N), dtype=bool)
    row_err = np.empty((G, N), dtype=np.float32)
    density = np.empty(G)
    argmax = scores.argmax(axis=1)
    for gi, th in enumerate(thetas):
        mask = scores >= th
        mask[np.arange(N), argmax] = True
        pm = np.where(mask, p, 0.0)
        out = (pm @ V) / pm.sum(axis=1, keepdims=True)
        err = np.linalg.norm(out - exact, axis=1) / vnorm
        row_err[gi] = err
        row_bad[gi] = err > tol
        density[gi] = mask.mean()
    return row_bad, row_err, density


def make_stream(seed, T=200, h=6.0, r=8, N=128, M=256, tol=0.03):
    """h may be a scalar or a length-T schedule."""
    rng = np.random.default_rng(seed)
    hs = np.full(T, float(h)) if np.isscalar(h) else np.asarray(h, dtype=float)
    assert len(hs) == T
    G = len(THETAS)
    row_bad = np.empty((T, G, N), dtype=bool)
    row_err = np.empty((T, G, N), dtype=np.float32)
    density = np.empty((T, G))
    for t in range(T):
        row_bad[t], row_err[t], density[t] = _chunk_curves(
            rng, hs[t], r=r, N=N, M=M, tol=tol)
    return Stream(row_bad=row_bad, row_err=row_err, density=density, h=hs)


def calibrate_theta(stream: Stream, target=0.05) -> int:
    """Largest theta index whose mean true bad rate meets target (offline)."""
    ok = np.where(stream.bad_rate.mean(axis=0) <= target)[0]
    return int(ok.max()) if len(ok) else 0


def topk_curve(seed, h=6.0, r=8, N=128, M=256, tol=0.03, chunks=24):
    """Bad rate / density for fixed top-k masks (density pinned per row)."""
    rng = np.random.default_rng(seed)
    bad = np.empty((chunks, len(TOPK_FRACS)))
    for c in range(chunks):
        scores = rng.normal(size=(N, M))
        rel = np.argsort(rng.random((N, M)), axis=1)[:, :r]
        np.put_along_axis(scores, rel,
                          np.take_along_axis(scores, rel, 1) + h
                          + 0.5 * rng.normal(size=(N, r)), axis=1)
        V = rng.normal(size=(M, 8))
        vnorm = np.linalg.norm(V, axis=1).mean()
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        exact = p @ V
        order = np.argsort(-scores, axis=1)
        for gi, frac in enumerate(TOPK_FRACS):
            k = max(1, int(round(frac * M)))
            mask = np.zeros_like(scores, dtype=bool)
            np.put_along_axis(mask, order[:, :k], True, axis=1)
            pm = np.where(mask, p, 0.0)
            out = (pm @ V) / pm.sum(axis=1, keepdims=True)
            err = np.linalg.norm(out - exact, axis=1) / vnorm
            bad[c, gi] = (err > tol).mean()
    return bad  # (chunks, len(TOPK_FRACS))


# --------------------------------------------------------------------------
# Certificates: upper confidence bounds on the cumulative bad rate
# --------------------------------------------------------------------------

def cert_hoeffding_tu(k, n, t, delta=0.05):
    """Time-uniform Azuma-Hoeffding with union bound over t (weights 1/t(t+1))."""
    if n == 0:
        return 1.0
    eps = math.sqrt(math.log(2.0 * t * (t + 1) / delta) / (2.0 * n))
    return min(1.0, k / n + eps)


def cert_hoeffding_fixed(k, n, t, delta=0.05):
    """Fixed-horizon Hoeffding (valid at one pre-chosen t only)."""
    if n == 0:
        return 1.0
    eps = math.sqrt(math.log(2.0 / delta) / (2.0 * n))
    return min(1.0, k / n + eps)


def cert_wald(k, n, t, delta=0.05):
    if n == 0:
        return 1.0
    p = k / n
    z = 1.6448536269514722  # one-sided 95%
    return min(1.0, p + z * math.sqrt(max(p * (1 - p), 1e-12) / n))


def cert_bernstein_tu(k, n, t, delta=0.05, var_sum=None):
    """Empirical-Bernstein flavour: variance-aware, time-uniform union bound.

    var_sum is the sum of per-sample conditional variance proxies p_i(1-p_i)
    estimated from the running rate; falls back to p(1-p)*n.
    """
    if n == 0:
        return 1.0
    p = k / n
    if var_sum is None:
        var_sum = p * (1 - p) * n
    L = math.log(2.0 * t * (t + 1) / delta)
    eps = math.sqrt(2.0 * var_sum * L) / n + 3.0 * L / n
    return min(1.0, p + eps)


def cert_betting(xs, delta=0.05):
    """Betting / e-process confidence sequence upper bound (aGRAPA-style).

    Wealth W(mu) = prod_i (1 + lam_i(mu) (x_i - mu)) with predictable
    plug-in lam_i; the upper bound is the largest mu not rejected by
    Ville's inequality at level delta. Valid time-uniformly for any
    stream of [0,1] losses whose conditional mean is <= mu, however the
    stream adapts to the past. Much sharper than Hoeffding when p is
    small, because it adapts to the observed variance.
    """
    xs = np.asarray(xs, dtype=float)
    n = len(xs)
    if n == 0:
        return 1.0
    cs = np.concatenate([[0.0], np.cumsum(xs)])[:-1]
    phat = (cs + 0.5) / (np.arange(n) + 1)
    var = np.maximum(phat * (1 - phat), 1e-4)
    thresh = math.log(1.0 / delta)

    def logwealth(mu):
        lam = np.clip((phat - mu) / (var + (phat - mu) ** 2),
                      -0.5 / max(1.0 - mu, 1e-9), 0.5 / max(mu, 1e-9))
        return np.log1p(np.maximum(lam * (xs - mu), -1.0 + 1e-12)).sum()

    if logwealth(0.999) < thresh:
        return 1.0
    lo, hi = float(xs.mean()), 1.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if logwealth(mid) >= thresh:
            hi = mid
        else:
            lo = mid
    return hi


CERTS = {
    'betting': None,  # needs raw samples; handled in _run
    'hoeffding_tu': cert_hoeffding_tu,
    'hoeffding_fixed': cert_hoeffding_fixed,
    'wald': cert_wald,
    'bernstein_tu': cert_bernstein_tu,
}


# --------------------------------------------------------------------------
# Controllers
# --------------------------------------------------------------------------

@dataclass
class Result:
    cum_bad_final: float
    cum_bad_peak: float          # peak cumulative rate, t >= 10
    mean_density: float
    cert_final: float
    cert_peak: float
    coverage_all: bool           # cert_t >= true cum rate for all t
    coverage_final: bool
    mean_theta: float
    total_cost: float            # density + spot-check dense fraction m/N
    final_theta: float
    cum_bad: np.ndarray = field(repr=False, default=None)
    thetas: np.ndarray = field(repr=False, default=None)
    cert: np.ndarray = field(repr=False, default=None)


def _run(provider, T, N, mode='assay', m=4, target=0.05, eta=0.09, seed=0,
         delta=0.05, window=20, adapt_every=1, deadband=0.0, ratchet=False,
         cert_type='betting', theta0_idx=None, loss='binary', warmup=0):
    """provider(t, theta_idx) -> (row_bad (N,) bool, row_err (N,), density)."""
    rng = np.random.default_rng(seed)
    cert_fn = CERTS[cert_type]
    G = len(THETAS)
    x = float(THETAS[theta0_idx] if theta0_idx is not None else THETAS[G // 2])
    k = n = 0
    err_sum = 0.0
    hist = []                    # (bad_count, m) per chunk for sliding window
    xs = []                      # sampled losses for betting certificate
    cum_bad_rows = 0.0
    cum_bad = np.empty(T)
    cert = np.empty(T)
    densities = np.empty(T)
    thetas_used = np.empty(T)
    coverage_all = True

    for t in range(1, T + 1):
        gi = int(min(G - 1, max(0, round(x / (THETAS[1] - THETAS[0])))))
        if mode == 'oracle':
            # provider exposes all thetas via special call
            gi = provider(t - 1, None)
        row_bad, row_err, dens = provider(t - 1, gi)
        densities[t - 1] = dens
        thetas_used[t - 1] = THETAS[gi]
        cum_bad_rows += row_bad.mean()
        cum_bad[t - 1] = cum_bad_rows / t

        if mode in ('assay', 'point', 'sliding'):
            idx = rng.choice(N, size=m, replace=False)
            kb = int(row_bad[idx].sum())
            k += kb
            n += m
            err_sum += float(np.clip(row_err[idx], 0, 1).sum())
            hist.append((kb, m))
            if loss == 'bounded':
                xs.extend(np.clip(row_err[idx], 0, 1).tolist())
            else:
                xs.extend(row_bad[idx].astype(float).tolist())
            if cert_type == 'betting':
                c = cert_betting(xs, delta)
            elif loss == 'bounded':
                c = cert_fn(err_sum, n, t, delta)
            else:
                c = cert_fn(k, n, t, delta)
            cert[t - 1] = c
            if mode == 'assay':
                signal = c
            elif mode == 'point':
                # Jeffreys-style floor: a zero count in n checks is evidence
                # for ~1/(2n), not for 0 -- without it log(target/signal)
                # slams theta up on every clean chunk (asymmetric guard).
                signal = (err_sum + 0.5) / (n + 1) if loss == 'bounded' \
                    else (k + 0.5) / (n + 1)
            else:  # sliding window point estimate, same floor
                w = hist[-window:]
                signal = (sum(a for a, _ in w) + 0.5) / (sum(b for _, b in w) + 1)
            if cert[t - 1] < cum_bad[t - 1] - 1e-12 and loss == 'binary':
                coverage_all = False
            if t % adapt_every == 0 and t > warmup:
                if signal > target or signal < target * (1 - deadband):
                    step = eta * math.log(target / max(signal, 1e-4))
                    step = max(-0.125, min(0.125, step))
                    if ratchet:
                        step = min(step, 0.0)
                    x = min(THETAS[-1], max(THETAS[0], x + step))
        else:
            cert[t - 1] = np.nan

    peak_from = min(10, T - 1)
    return Result(
        cum_bad_final=float(cum_bad[-1]),
        cum_bad_peak=float(cum_bad[peak_from:].max()),
        mean_density=float(densities.mean()),
        cert_final=float(cert[-1]) if mode in ('assay', 'point', 'sliding') else float('nan'),
        cert_peak=float(np.nanmax(cert)) if mode in ('assay', 'point', 'sliding') else float('nan'),
        coverage_all=bool(coverage_all),
        coverage_final=bool(cert[-1] >= cum_bad[-1]) if mode in ('assay', 'point', 'sliding') else False,
        mean_theta=float(thetas_used.mean()),
        total_cost=float(densities.mean() + (m / N if mode in ('assay', 'point', 'sliding') else 0.0)),
        final_theta=float(thetas_used[-1]),
        cum_bad=cum_bad, cert=cert, thetas=thetas_used,
    )


def run_stream(stream: Stream, mode='assay', target=0.05, **kw) -> Result:
    def provider(t, gi):
        if gi is None:  # oracle: largest theta meeting target this chunk
            ok = np.where(stream.bad_rate[t] <= target)[0]
            return int(ok.max()) if len(ok) else 0
        return stream.row_bad[t, gi], stream.row_err[t, gi], stream.density[t, gi]
    return _run(provider, stream.T, stream.N, mode=mode, target=target, **kw)


def run_adversarial(easy: Stream, hard: Stream, theta_switch=1.5, **kw) -> Result:
    """Stream adapts to theta: hard chunks whenever theta is aggressive."""
    def provider(t, gi):
        src = hard if THETAS[gi] >= theta_switch else easy
        return src.row_bad[t, gi], src.row_err[t, gi], src.density[t, gi]
    return _run(provider, easy.T, easy.N, **kw)


def run_tenants(streams, shared=True, mode='assay', target=0.05, seed=0, **kw):
    """Interleaved tenants. Shared: one theta + one certificate for all.
    Per-tenant: independent theta/certificate each (round-robin chunks)."""
    T = streams[0].T
    if not shared:
        return [run_stream(s, mode=mode, target=target, seed=seed + i, **kw)
                for i, s in enumerate(streams)]
    # shared: merge into one stream by interleaving chunks
    def interleave(attr):
        arrs = [getattr(s, attr) for s in streams]
        return np.stack(arrs, axis=1).reshape(
            (T * len(streams),) + arrs[0].shape[1:])
    merged = Stream(row_bad=interleave('row_bad'), row_err=interleave('row_err'),
                    density=interleave('density'), h=interleave('h'))
    return run_stream(merged, mode=mode, target=target, seed=seed, **kw)
