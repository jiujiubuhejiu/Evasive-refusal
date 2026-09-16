"""Scientific contracts for the offline cross-cycle correlation."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from scipy import stats

spec = importlib.util.spec_from_file_location("c18", Path(__file__).resolve().parents[1] /
                                            "scripts/analyze_cycle18_projection_attention.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    qids = [f"q{i:02}" for i in range(37)]
    split = {"A": qids[:19], "B": qids[19:]}
    projections, attention, labels, refusal = [], [], [], []
    for i, q in enumerate(qids):
        held = "A" if q in split["A"] else "B"
        train = "B" if held == "A" else "A"
        projections.append(dict(qid=q, heldout_fold=held, train_fold=train,
                                k0_projection=float(i), k4_projection=-.5,
                                k0_minus_k4_projection=i+.5))
        labels.append(dict(qid=q, cell="RUF", a_hard_record_id=q+"hard"))
        refusal.append(dict(qid=q, direction="v_RUF", group="RUF", projection=-.5,
                            train_half=train, evaluation_half=held, record_id=q+"hard"))
        for site in m.SITES:
            for layer in m.LAYERS:
                for cond in ("k0", "k4R"):
                    attention.append(dict(qid=q, cell="RUF", condition=cond, site=site,
                                          layer=layer, gold_share=1. if cond=="k0" else .2+i/100))
    for i in range(90):
        for site in m.SITES:
            for layer in m.LAYERS:
                for cond in ("k0", "k4R"):
                    attention.append(dict(qid=f"robust{i}", cell="ROBUST_CAG", condition=cond,
                                          site=site, layer=layer, gold_share=.5))
    return projections, attention, split, labels, refusal


class Contracts(unittest.TestCase):
    def test_join_order_sign_coverage(self):
        args = fixture()
        a = m.join_rows(*args)
        b = m.join_rows(list(reversed(args[0])), list(reversed(args[1])), *args[2:])
        self.assertEqual(a, b)
        self.assertAlmostEqual(a[0]["assistant_boundary_l9_loss"], .8)
        self.assertEqual(len(a), 37)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            m.join_rows(args[0]+[args[0][0]], *args[1:])
        with self.assertRaisesRegex(ValueError, "coverage"):
            m.join_rows(args[0], args[1][1:], *args[2:])
        args[0][0]["train_fold"] = args[0][0]["heldout_fold"]
        with self.assertRaisesRegex(ValueError, "opposite-half"):
            m.join_rows(*args)

    def test_correlation_and_holm_reference(self):
        x = np.array([1., 3., 2., 7., 4., 6.])
        y = np.array([2., -1., 0., 4., 3., 5.])
        self.assertAlmostEqual(float(m.corr(x, y)), float(np.corrcoef(x, y)[0, 1]))
        self.assertAlmostEqual(float(m.corr(x, y)), float(stats.pearsonr(x, y).statistic))
        np.testing.assert_allclose(m.holm([.04, .01]), [.04, .02])
        np.testing.assert_allclose(m.holm([.03, .04]), [.06, .06])
        with self.assertRaisesRegex(ValueError, "Constant"):
            m.corr(np.ones(6), y)

    def test_fold_offset_confound_and_stratified_resampling(self):
        halves = np.array(["A"]*4+["B"]*4)
        base = np.tile([1., 2., 3., 4.], 2)
        x = base + np.repeat([0., 100.], 4)
        y = -base + np.repeat([0., 100.], 4)
        self.assertGreater(float(m.corr(x, y)), .99)
        self.assertAlmostEqual(float(m.corr(m.center_by_half(x, halves),
                                           m.center_by_half(y, halves))), -1.)
        for permutation in (False, True):
            ix = m.indices(halves, 100, 123, permutation)
            self.assertTrue(np.all(halves[ix] == halves))
            if permutation:
                np.testing.assert_array_equal(np.sort(ix, axis=1),
                                              np.tile(np.arange(8), (100, 1)))
        # Recenter each bootstrap draw, not the original sample means.
        ix = m.indices(halves, 100, 123)
        centered = m.center_by_half(x[ix], halves)
        np.testing.assert_allclose(centered[:, :4].mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(centered[:, 4:].mean(axis=1), 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
