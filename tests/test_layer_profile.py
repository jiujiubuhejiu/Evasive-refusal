"""Small mathematical and data-integrity checks; no research/model calls."""
import math
import unittest

import numpy as np

from layer_profile import as_int, auroc, index_rows, is_ser, json_safe, mcnemar_exact, within_cell_auroc


class LayerProfileTests(unittest.TestCase):
    def test_auc_ties_and_absent_class(self):
        self.assertEqual(auroc(np.array([1., 1., 2., 0.]), np.array([1, 0, 1, 0])), 0.875)
        self.assertTrue(math.isnan(auroc(np.array([1.]), np.array([1]))))

    def test_cell_matching_removes_cross_cell_comparisons(self):
        scores = np.array([10., 9., 1., 0.])
        labels = np.array([1, 0, 1, 0])
        self.assertEqual(auroc(scores, labels), 0.75)
        self.assertEqual(within_cell_auroc(scores, labels, [(2, 0)] * 2 + [(4, 0)] * 2), 1.0)

    def test_cell_auc_uses_pair_counts(self):
        # First cell: one losing pair. Second: four winning pairs.
        scores = np.array([0., 1., 2., 2., 0., 0.])
        labels = np.array([1, 0, 1, 1, 0, 0])
        self.assertEqual(within_cell_auroc(scores, labels, [(2, 0)] * 2 + [(3, 0)] * 4), 0.8)

    def test_mcnemar_degenerate_and_asymmetric(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(6, 0), 0.03125)
        self.assertEqual(mcnemar_exact(0, 6), 0.03125)

    def test_unknown_labels_are_not_controls(self):
        self.assertTrue(is_ser("ser"))
        self.assertFalse(is_ser("DILIGENT"))
        with self.assertRaises(ValueError):
            is_ser("UNKNOWN")

    def test_duplicate_keys_and_noninteger_doses_fail(self):
        with self.assertRaises(ValueError):
            index_rows([{"qid": "a", "k": 0}, {"qid": "a", "k": "0"}], "test")
        for value in [True, 0.5, "filler", None, float("inf")]:
            self.assertIsNone(as_int(value))
        self.assertEqual(as_int("4"), 4)

    def test_undefined_statistics_are_json_null(self):
        self.assertEqual(json_safe({"auc": float("nan"), "layers": [float("inf"), 1.]}),
                         {"auc": None, "layers": [None, 1.]})


if __name__ == "__main__":
    unittest.main()
