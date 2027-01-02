"""Small deterministic checks requiring only the core dependencies."""

import unittest
from unittest.mock import patch

import numpy as np

from run import example
from fcrl import predict
from fcrl.core import METHODS, feedback
from fcrl.data import repair_initialization, sampling_split
from fcrl.evaluation import common_aci, metrics, paired_interval


class FCRLTests(unittest.TestCase):
    def test_feedback_timing_and_missing_labels(self):
        C = np.tile([0., 1., 3., 8.], (26, 1, 1))
        y = np.arange(26.).reshape(-1, 1) + 5
        valid = np.ones_like(y, bool)
        valid[22] = False
        C[24] += 2
        X, G = feedback(C, y, valid, "FCRL")
        np.testing.assert_array_equal(G[0, 0], [0, 0, 0])
        self.assertEqual(X[23, 0, 0], 0)
        self.assertEqual(X[24, 0, 0], 24)
        np.testing.assert_array_equal(G[24, 0], [26, 24, 3])

    def test_current_and_future_labels_cannot_change_issued_intervals(self):
        C, H, y, valid, _ = example()
        for method in METHODS:
            original, _ = predict(C, H, y, valid, method)
            for t in (48, 73):
                altered = y.copy()
                altered[t:] += 8
                changed, _ = predict(C, H, altered, valid, method)
                for a, b in [(original, changed), (common_aci(original, y, valid),
                                                   common_aci(changed, altered, valid))]:
                    np.testing.assert_array_equal(a[:, :t + 1], b[:, :t + 1])

    def test_refits_and_retrieval_fallback(self):
        C, H, y, valid, _ = example()
        pair, log = predict(C, H, y, valid)
        self.assertEqual([r["t"] for r in log], [48, 96])
        self.assertAlmostEqual(metrics(pair, y, valid)["winkler"], 1.016375, places=5)
        for r in log:
            p = np.array([r[f"p{i}"] for i in range(12)])
            self.assertAlmostEqual(p[:4].sum(), 1.0, places=6)
            self.assertTrue(np.all(p[:8] >= 0) and np.all(p[9:] >= 0))
            self.assertLessEqual(abs(p[8]), 1)
        C[88, 0, 0] = np.nan
        pair, _ = predict(C, H, y, valid)
        np.testing.assert_array_equal(pair[:, 88, 0], C[88, 0, 2] + np.array([-1, 1]) * H[88, 0, 2])

    def test_failed_fit_preserves_initial_weights(self):
        C, H, y, valid, _ = example()
        with patch("fcrl.core.minimize") as solver:
            solver.return_value.success = False
            pair, log = predict(C, H, y, valid)
        self.assertTrue(all(not entry["success"] for entry in log))
        np.testing.assert_allclose(pair[0], (C - H)[..., :3].mean(-1))

    def test_inclusive_coverage_mask_and_two_tails(self):
        y = np.array([[1., 3., 0., 5., -100.]])
        pair = np.stack([np.ones_like(y), np.full_like(y, 3)])
        m = metrics(pair, y, y != -100)
        self.assertEqual(m, dict(n=4, hits=2, coverage=0.5, width=2, winkler=17))

    def test_bootstrap_keeps_partial_block(self):
        y = np.zeros((49, 2))
        valid = np.ones_like(y, bool)
        full = np.stack([y - 1, y + 1])
        full[:, -1] *= 2
        low, high = paired_interval(full, np.stack([y - 2, y + 2]), y, valid)
        self.assertEqual((low, high), (0, 50))

    def test_sampling_requires_both_indices_and_keeps_gaps(self):
        indices = dict(valid_input_indices=np.delete(np.arange(4000), 3900),
                       calib_indices=np.arange(3800), test_indices=np.arange(3800, 4000))
        _, history, test = sampling_split(indices, shift=8)
        self.assertEqual((history[0], history[-1]), (600, 3799))
        self.assertEqual((test[0], test[-1]), (3800, 3991))
        self.assertNotIn(3892, test)
        self.assertNotIn(3900, test)

    def test_both_arima_batches_use_available_levels(self):
        levels = np.arange(80, dtype=np.float32)[:, None] ** 2
        for shift, lag in [(8, 8), (7, 14)]:
            residuals = np.zeros_like(levels)
            repair_initialization(residuals, levels, [20, 50], shift, lag)
            rows = np.r_[20:20 + shift, 50:50 + shift]
            np.testing.assert_array_equal(levels[rows] - residuals[rows], levels[rows - lag])
            self.assertEqual(np.count_nonzero(residuals), 2 * shift)
