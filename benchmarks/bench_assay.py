"""Benchmarks for assay-lab. Run: python benchmarks/bench_assay.py

All numbers are toy-simulation numbers (synthetic scores, exact oracle),
averaged over seeds. Target bad-row rate 5% unless stated; m=4 spot checks
per chunk unless stated; theta starts at the offline-calibrated value.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from assay_lab import THETAS, calibrate_theta, make_stream, run_adversarial
from assay_lab.core import TOPK_FRACS, run_stream, run_tenants, topk_curve

SEEDS = list(range(5))
T = 200


def agg(results):
    keys = ['cum_bad_final', 'cum_bad_peak', 'mean_density', 'cert_final',
            'coverage_all', 'coverage_final', 'mean_theta']
    return {k: float(np.mean([getattr(r, k) for r in results])) for k in keys}


def show(label, a):
    print(f"  {label:<22} cum={a['cum_bad_final']:.4f} peak={a['cum_bad_peak']:.4f} "
          f"dens={a['mean_density']:.3f} cert={a['cert_final']:.4f} "
          f"cov_all={a['coverage_all']:.2f} theta={a['mean_theta']:.2f}")


_CACHE = {}

def streams(h, seeds=SEEDS, **kw):
    key = (str(h) if np.isscalar(h) else h.tobytes(), tuple(sorted(kw.items())),
           tuple(seeds))
    if key not in _CACHE:
        _CACHE[key] = [make_stream(s, T=T, h=h, **kw) for s in seeds]
    return _CACHE[key]


def run_all(sts, idx, **kw):
    return agg([run_stream(st, theta0_idx=idx, seed=1000 + i, **kw)
                for i, st in enumerate(sts)])


def main():
    t0 = time.time()
    cal = make_stream(100, T=40, h=6.0)
    idx = calibrate_theta(cal, 0.05)
    print(f"calibrated theta={THETAS[idx]:.3f} "
          f"(calib bad={cal.bad_rate.mean(0)[idx]:.4f}, "
          f"density={cal.density.mean(0)[idx]:.3f})")

    stat = streams(6.0)
    shift_h = np.concatenate([np.full(100, 6.0), np.full(100, 5.5)])
    shift = streams(shift_h)

    print("\n[1] Stationary stream, controllers")
    for mode in ['fixed', 'assay', 'point', 'sliding', 'oracle']:
        show(mode, run_all(stat, idx, mode=mode, m=4))

    print("\n[2] Shift stream (h 6.0 -> 5.5 at chunk 100), controllers")
    for mode in ['fixed', 'assay', 'point', 'sliding', 'oracle']:
        show(mode, run_all(shift, idx, mode=mode, m=4))

    print("\n[3] Shift magnitude sweep (cum / density)")
    for h2 in [5.85, 5.7, 5.4]:  # 6.0/5.5 are tables [1]/[2]
        sts = streams(np.concatenate([np.full(100, 6.0), np.full(100, h2)]))
        cells = []
        for mode in ['fixed', 'assay', 'sliding', 'oracle']:
            a = run_all(sts, idx, mode=mode, m=4)
            cells.append(f"{mode} {a['cum_bad_final']:.3f}/{a['mean_density']:.3f}")
        print(f"  h2={h2:.2f}  " + "  ".join(cells))

    print("\n[4] Spot checks per chunk m (shift stream, assay)")
    m_sweep = {}
    for m in [1, 2, 4, 8, 16, 32]:
        m_sweep[m] = run_all(shift, idx, mode='assay', m=m)
        show(f"m={m}", m_sweep[m])

    print("\n[5] Target sweep (stationary; recalibrated theta per target)")
    for target in [0.01, 0.02, 0.05, 0.10]:
        i2 = calibrate_theta(cal, target)
        cells = []
        for mode in ['fixed', 'assay', 'oracle']:
            a = run_all(stat, i2, mode=mode, m=4, target=target)
            cells.append(f"{mode} cum={a['cum_bad_final']:.3f} "
                         f"dens={a['mean_density']:.3f} cert={a['cert_final']:.3f}")
        print(f"  target={target:.2f} theta0={THETAS[i2]:.3f}  " + "  ".join(cells))

    print("\n[6] Guard gain eta x warmup (shift stream, assay)")
    for warmup in [0, 25, 50]:
        for eta in [0.04, 0.09, 0.18]:
            a = run_all(shift, idx, mode='assay', m=4, eta=eta, warmup=warmup)
            show(f"warmup={warmup} eta={eta}", a)

    print("\n[7] Certificate type as guard signal (shift stream)")
    for ct in ['betting', 'hoeffding_tu', 'bernstein_tu', 'hoeffding_fixed', 'wald']:
        show(ct, run_all(shift, idx, mode='assay', m=4, cert_type=ct))

    print("\n[8] Certificate coverage only (eta=0, fixed theta, delta=0.05)")
    for name, sts in [('stationary', stat), ('shift', shift)]:
        for ct in ['betting', 'hoeffding_tu', 'wald']:
            a = run_all(sts, idx, mode='assay', m=4, eta=0.0, cert_type=ct)
            print(f"  {name:<11} {ct:<14} cov_all={a['coverage_all']:.2f} "
                  f"cov_final={a['coverage_final']:.2f} cert={a['cert_final']:.4f} "
                  f"cum={a['cum_bad_final']:.4f}")

    print("\n[9] Ordering of 50 hard chunks among 150 easy (peak cumulative)")
    orderings = {
        'hard-first': np.concatenate([np.full(50, 5.5), np.full(150, 6.0)]),
        'hard-middle': np.concatenate([np.full(75, 6.0), np.full(50, 5.5),
                                       np.full(75, 6.0)]),
        'hard-last': np.concatenate([np.full(150, 6.0), np.full(50, 5.5)]),
        'hard-spread': np.where(np.arange(T) % 4 == 0, 5.5, 6.0),
    }
    for name, h in orderings.items():
        sts = streams(h, seeds=SEEDS[:4])
        cells = []
        for mode in ['fixed', 'assay', 'sliding']:
            a = run_all(sts, idx, mode=mode, m=4)
            cells.append(f"{mode} cum={a['cum_bad_final']:.3f} "
                         f"peak={a['cum_bad_peak']:.3f} dens={a['mean_density']:.3f}")
        print(f"  {name:<12} " + "  ".join(cells))

    print("\n[10] Tenants: easy h=6.2 + hard h=5.5, shared vs per-tenant")
    for shared in [True, False]:
        dens, cums = [], [[], []]
        for s in SEEDS:
            easy = make_stream(s, T=100, h=6.2)
            hard = make_stream(s + 50, T=100, h=5.5)
            if shared:
                r = run_tenants([easy, hard], shared=True, theta0_idx=idx,
                                seed=1000 + s)
                dens.append(r.mean_density)
                # per-tenant true rates under the shared theta trajectory
                for j, st in enumerate([easy, hard]):
                    th = r.thetas[j::2]
                    gi = np.array([int(np.argmin(abs(THETAS - x))) for x in th])
                    cums[j].append(st.bad_rate[np.arange(100), gi].mean())
            else:
                rs = run_tenants([easy, hard], shared=False, theta0_idx=idx,
                                 seed=1000 + s)
                dens.append(np.mean([r.mean_density for r in rs]))
                for j, r in enumerate(rs):
                    cums[j].append(r.cum_bad_final)
        print(f"  {'shared' if shared else 'per-tenant':<11} "
              f"easy_cum={np.mean(cums[0]):.4f} hard_cum={np.mean(cums[1]):.4f} "
              f"dens={np.mean(dens):.3f}")

    print("\n[11] Adversarial stream (hard iff theta >= 1.0; adapts to guard)")
    for mode in ['assay', 'point', 'sliding', 'fixed']:
        rs = []
        for s in SEEDS:
            easy = make_stream(s, T=T, h=6.2)
            hard = make_stream(s + 50, T=T, h=5.3)
            rs.append(run_adversarial(easy, hard, theta_switch=1.0, mode=mode,
                                      m=4, theta0_idx=idx, seed=1000 + s))
        show(mode, agg(rs))

    print("\n[12] Mask shape at matched density: threshold vs top-k")
    bad_topk = np.concatenate([topk_curve(s, chunks=24) for s in SEEDS[:4]])
    thr_bad = np.concatenate([st.bad_rate[:, :] for st in stat[:4]])
    thr_dens = np.concatenate([st.density for st in stat[:4]])
    for gi, frac in enumerate(TOPK_FRACS):
        # threshold column with closest mean density
        gj = int(np.argmin(abs(thr_dens.mean(0) - frac)))
        print(f"  dens~{frac:.2f} topk bad={bad_topk[:, gi].mean():.4f}"
              f"+/-{bad_topk[:, gi].std():.4f}  "
              f"thr(theta={THETAS[gj]:.3f},dens={thr_dens[:, gj].mean():.3f}) "
              f"bad={thr_bad[:, gj].mean():.4f}+/-{thr_bad[:, gj].std():.4f}")

    print("\n[13] Guard variants (shift stream, assay)")
    for label, kw in [('base', {}), ('deadband=0.3', {'deadband': 0.3}),
                      ('ratchet', {'ratchet': True}),
                      ('adapt_every=8', {'adapt_every': 8}),
                      ('window=5 sliding', None)]:
        if kw is None:
            show(label, run_all(shift, idx, mode='sliding', m=4, window=5))
        else:
            show(label, run_all(shift, idx, mode='assay', m=4, **kw))

    print("\n[14] Bounded loss vs binary; tolerance sweep (shift stream)")
    a = run_all(shift, idx, mode='assay', m=4, loss='bounded')
    show('bounded (mean err<=5%)', a)
    a = run_all(shift, idx, mode='assay', m=4, loss='binary')
    show('binary (bad<=5%)', a)
    for tol in [0.015, 0.03, 0.06]:
        sts = streams(shift_h, seeds=SEEDS[:4], tol=tol)
        show(f'tol={tol}', run_all(sts, idx, mode='assay', m=4))

    print("\n[15] Spot-check overhead accounting (density from [4])")
    for m in [1, 2, 4, 8, 16]:
        a = m_sweep[m]
        print(f"  m={m:<3} dens={a['mean_density']:.3f} "
              f"check@N=128 {m/128:.3f}  check@N=4096 {m/4096:.4f}  "
              f"total@4096 {a['mean_density'] + m/4096:.3f} cum={a['cum_bad_final']:.4f}")

    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
