import math
import unittest

import numpy as np

from assay_lab.core import (THETAS, Stream, calibrate_theta, cert_betting,
                            cert_hoeffding_tu, cert_wald, make_stream,
                            run_adversarial, run_stream, run_tenants,
                            topk_curve)


class TestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = make_stream(100, T=40, h=6.0)
        cls.idx = calibrate_theta(cls.cal, 0.05)

    def test_shapes(self):
        st = make_stream(1, T=10, h=6.0)
        self.assertEqual(st.row_bad.shape, (10, len(THETAS), 128))
        self.assertEqual(st.density.shape, (10, len(THETAS)))

    def test_density_decreasing_in_theta(self):
        d = self.cal.density.mean(axis=0)
        self.assertTrue(np.all(np.diff(d) <= 1e-9))

    def test_bad_rate_increasing_in_theta(self):
        b = self.cal.bad_rate.mean(axis=0)
        self.assertTrue(np.all(np.diff(b) >= -0.02))

    def test_harder_stream_more_bad(self):
        easy = make_stream(2, T=30, h=6.5)
        hard = make_stream(2, T=30, h=5.0)
        gi = self.idx
        self.assertGreater(hard.bad_rate[:, gi].mean(),
                           easy.bad_rate[:, gi].mean() + 0.1)

    def test_calibration_meets_target(self):
        self.assertLessEqual(self.cal.bad_rate.mean(axis=0)[self.idx], 0.05)

    def test_schedule_length(self):
        st = make_stream(3, T=12, h=np.linspace(6, 5, 12))
        self.assertEqual(st.T, 12)
        with self.assertRaises(AssertionError):
            make_stream(3, T=12, h=np.linspace(6, 5, 11))

    def test_topk_bad_decreasing(self):
        bad = topk_curve(4, chunks=12).mean(axis=0)
        self.assertTrue(np.all(np.diff(bad) <= 0.02))


class TestCertificates(unittest.TestCase):
    def test_betting_all_zero(self):
        u = cert_betting([0.0] * 480)
        self.assertLess(u, 0.02)
        self.assertGreater(u, 0.0)

    def test_betting_sharper_than_hoeffding_at_small_p(self):
        rng = np.random.default_rng(0)
        xs = (rng.random(480) < 0.03).astype(float)
        self.assertLess(cert_betting(xs),
                        cert_hoeffding_tu(int(xs.sum()), 480, 120))

    def test_betting_coverage_iid(self):
        rng = np.random.default_rng(1)
        cov = np.mean([cert_betting((rng.random(480) < 0.05).astype(float)) >= 0.05
                       for _ in range(60)])
        self.assertGreaterEqual(cov, 0.9)

    def test_betting_monotone_in_k(self):
        base = [0.0] * 100
        u0 = cert_betting(base)
        u1 = cert_betting([1.0] + base[1:])
        u2 = cert_betting([1.0] * 10 + base[10:])
        self.assertLess(u0, u1)
        self.assertLess(u1, u2)

    def test_wald_can_undercover(self):
        # constructed: sample rate far below true rate -> Wald bound below it
        self.assertLess(cert_wald(0, 480, 120), 0.03)


class TestControllers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = make_stream(100, T=40, h=6.0)
        cls.idx = calibrate_theta(cls.cal, 0.05)
        cls.shift = make_stream(
            1, T=200, h=np.concatenate([np.full(100, 6.0), np.full(100, 5.5)]))

    def test_fixed_violates_under_shift(self):
        r = run_stream(self.shift, mode='fixed', theta0_idx=self.idx, seed=7)
        self.assertGreater(r.cum_bad_final, 0.08)

    def test_assay_beats_fixed_under_shift(self):
        a = run_stream(self.shift, mode='assay', m=4,
                       theta0_idx=self.idx, seed=7)
        f = run_stream(self.shift, mode='fixed', theta0_idx=self.idx, seed=7)
        self.assertLess(a.cum_bad_final, f.cum_bad_final)
        self.assertGreater(a.mean_density, f.mean_density)  # safety costs density

    def test_assay_certificate_covers(self):
        r = run_stream(self.shift, mode='assay', m=4,
                       theta0_idx=self.idx, seed=7)
        self.assertTrue(r.coverage_all)
        self.assertGreaterEqual(r.cert_final, r.cum_bad_final)

    def test_oracle_density_lower_bound(self):
        o = run_stream(self.shift, mode='oracle', theta0_idx=self.idx, seed=7)
        a = run_stream(self.shift, mode='assay', m=4,
                       theta0_idx=self.idx, seed=7)
        self.assertLess(o.mean_density, a.mean_density)
        self.assertLessEqual(o.cum_bad_final, 0.05)

    def test_more_checks_tighter_certificate(self):
        r4 = run_stream(self.shift, mode='assay', m=4, eta=0.0,
                        theta0_idx=self.idx, seed=7)
        r32 = run_stream(self.shift, mode='assay', m=32, eta=0.0,
                         theta0_idx=self.idx, seed=7)
        self.assertLess(r32.cert_final, r4.cert_final)

    def test_adversarial_certificate_covers(self):
        easy = make_stream(5, T=200, h=6.2)
        hard = make_stream(6, T=200, h=5.3)
        r = run_adversarial(easy, hard, mode='assay', m=4,
                            theta0_idx=self.idx, seed=7)
        self.assertTrue(r.coverage_all)

    def test_tenants_shared_vs_per(self):
        easy = make_stream(5, T=100, h=6.2)
        hard = make_stream(6, T=100, h=5.5)
        shared = run_tenants([easy, hard], shared=True, theta0_idx=self.idx, seed=7)
        per = run_tenants([easy, hard], shared=False, theta0_idx=self.idx, seed=7)
        self.assertEqual(len(per), 2)
        self.assertTrue(np.isfinite(shared.cum_bad_final))

    def test_ratchet_never_raises_theta(self):
        r = run_stream(self.shift, mode='assay', m=4, ratchet=True,
                       theta0_idx=self.idx, seed=7)
        self.assertTrue(np.all(np.diff(r.thetas) <= 1e-9))

    def test_bounded_loss_runs(self):
        r = run_stream(self.shift, mode='assay', m=4, loss='bounded',
                       theta0_idx=self.idx, seed=7)
        self.assertTrue(np.isfinite(r.cert_final))


if __name__ == '__main__':
    unittest.main()
