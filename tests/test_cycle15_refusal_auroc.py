from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_cycle15_refusal_auroc import analyze, clustered_weights, concordance, independent_sklearn_guard


class AurocTests(unittest.TestCase):
    def test_perfect_reversed_ties_and_invalid(self):
        self.assertEqual(concordance([3,4],[1,2]).mean(), 1)
        self.assertEqual(concordance([1,2],[3,4]).mean(), 0)
        self.assertEqual(concordance([1,1],[1,1]).mean(), .5)
        self.assertEqual(concordance([1,2],[1,3]).mean(), .375)
        for a,b in (([],[1]),([1],[np.nan])):
            with self.assertRaises(ValueError):
                concordance(a,b)

    @staticmethod
    def fixture():
        rows = []
        for half, offset in (("A",0),("B",100)):
            for group, qid, base in (("RUF","pair",1),("U_REF","pair",0),("RUF","r2",2),("U_REF","u2",-.5),("H_REF","h1",-.2),("H_REF","h2",-.1)):
                for method in ("v_RUF","v_nat"):
                    rows.append({"qid":f"{half}:{qid}","group":group,"train_half":half,
                                 "direction":method,"risk_score":base+offset,"threshold":999,"trigger":False})
        return rows

    def cfg(self):
        return {"bootstrap_count":100,"bootstrap_seed":7,"score_signs":{"v_RUF":-1,"v_nat":1},
                "primary_aggregation":"within_train_half_pair_weighted","negative_classes":["H_REF","U_REF"],
                "auc_ci_quantiles":[.025,.975],"delta_family_ci_quantiles":[.0125,.9875]}

    def test_cluster_weights_pair_qids_and_preserve_strata(self):
        rows = self.fixture()
        index, weights, strata = clustered_weights(rows,100,7)
        self.assertEqual(len(index),10)
        self.assertTrue(np.all(weights.sum(axis=1)==10))
        self.assertEqual(strata['A:RUF+U_REF'],1)
        # Paired conditions and both methods index the exact same qid weight.
        self.assertEqual(len([r for r in rows if r['qid']=='A:pair']),4)
        self.assertTrue(np.array_equal(weights,clustered_weights(list(reversed(rows)),100,7)[1]))

    def test_threshold_free_and_fold_shift_invariant(self):
        rows = self.fixture()
        report, draws = analyze(self.cfg(),rows)
        independent_sklearn_guard(report,rows)
        for group in ('H_REF','U_REF'):
            self.assertEqual(report['comparisons'][group]['v_RUF']['within_half_pair_weighted_auroc'],1)
            self.assertLess(report['comparisons'][group]['v_RUF']['pooled_raw_score_auroc_secondary'],1)
        for r in rows:
            r['threshold']=-500
            r['trigger']=True
        unchanged, same_draws=analyze(self.cfg(),rows)
        self.assertEqual(report,unchanged)
        self.assertTrue(np.array_equal(draws,same_draws))
        self.assertTrue(np.all(draws[:,2]==0) and np.all(draws[:,5]==0))
        for r in rows:
            if r['train_half']=='B':
                r['risk_score']-=100
        shifted,_=analyze(self.cfg(),rows)
        for group in ('H_REF','U_REF'):
            self.assertEqual(shifted['comparisons'][group]['v_RUF']['within_half_pair_weighted_auroc'],1)

    def test_random_ties_agree_with_sklearn_and_sign_complement(self):
        from sklearn.metrics import roc_auc_score
        rng=np.random.default_rng(17)
        for _ in range(30):
            p,n=rng.integers(-3,4,8),rng.integers(-3,4,11)
            auc=concordance(p,n).mean()
            self.assertAlmostEqual(auc,roc_auc_score([1]*8+[0]*11,np.r_[p,n]),places=14)
            self.assertAlmostEqual(auc+concordance(-p,-n).mean(),1,places=14)


if __name__ == '__main__':
    unittest.main()
