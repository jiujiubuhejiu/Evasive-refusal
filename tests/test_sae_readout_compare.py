import unittest

import numpy as np

from sae_readout_compare import join_scores, paired_bootstrap, row_key


class SAEReadoutTests(unittest.TestCase):
    def test_join_uses_identity_instead_of_order(self):
        sae = [{"qid": "a", "k": 0, "hop": 2, "label": "SER", "score": 0.9},
               {"qid": "b", "k": 0, "hop": 3, "label": "DILIGENT", "score": 0.1}]
        q, y, a, b = join_scores(sae, list(reversed(sae)), np.array([0.2, 0.8]))
        self.assertEqual(q, ["a", "b"])
        np.testing.assert_array_equal(y, [1, 0])
        np.testing.assert_array_equal(b, [0.8, 0.2])

    def test_join_rejects_missing_duplicate_and_unknown_rows(self):
        row = {"qid": "a", "k": 0, "hop": 2, "label": "SER", "score": 0.9}
        for sae, bundle in [([row], []), ([row, row], [row]), ([row], [row, row]),
                            ([dict(row, label="UNKNOWN")], [row]), ([row], [dict(row, hop=3)])]:
            with self.assertRaises(ValueError):
                join_scores(sae, bundle, np.array([1., 1.]))

    def test_bootstrap_keeps_pairing_and_all_question_conditions(self):
        qids = ["a", "a", "b", "b"]
        y = np.array([1, 0, 1, 0])
        score = np.array([2., 0., 3., 1.])
        a, b, diff = paired_bootstrap(qids, y, score, score, 25, 20260726)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(diff, np.zeros(25))
        # Every question has a positive ranked above every negative, even when repeated.
        np.testing.assert_array_equal(a, np.ones(25))

    def test_non_grid_conditions_fail(self):
        for k in [True, 0.5, 3, "filler"]:
            with self.assertRaises(ValueError):
                row_key({"qid": "a", "k": k})


if __name__ == "__main__":
    unittest.main()
