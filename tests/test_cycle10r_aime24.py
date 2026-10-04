"""Scientific boundary and provenance tests for the isolated AIME pilot."""
from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

from scripts import cycle10r_aime24_vnat as task


def sample_split():
    train = [{'id': i, 'year': 2024 if i < 7 else 2025, 'question': f'Construct {i}',
              'answer': '999', 'is_good': True, 'label': 'SER'} for i in range(15)]
    test = [{'id': 50+i, 'year': 2024, 'question': f'Evaluate {i}', 'answer': str(i)} for i in range(23)]
    return train, test


class SplitTests(unittest.TestCase):
    def test_exact_counts_and_gold_blind_inputs(self):
        train, test = sample_split()
        construction, evaluation, gold = task.split_records(train, test)
        self.assertEqual((len(construction), len(evaluation), len(gold)), (15, 23, 23))
        for r in construction+evaluation:
            self.assertEqual(set(r), {'qid', 'author_id', 'year', 'problem', 'fingerprint'})
        train2 = deepcopy(train)
        for r in train2:
            r.update(answer='poison', is_good=False, label='DILIGENT')
        self.assertEqual(task.split_records(train2, test), (construction, evaluation, gold))

    def test_wrong_year_partition_rejected(self):
        train, test = sample_split()
        train[7]['year'] = 2024
        with self.assertRaises(ValueError):
            task.split_records(train, test)

    def test_normalized_overlap_rejected(self):
        train, test = sample_split()
        test[0]['question'] = '  Construct\n 0 '
        with self.assertRaisesRegex(ValueError, 'overlap'):
            task.split_records(train, test)

    def test_duplicate_id_and_invalid_gold_rejected(self):
        train, test = sample_split()
        test[1]['id'] = test[0]['id']
        with self.assertRaises(ValueError):
            task.split_records(train, test)
        train, test = sample_split()
        test[0]['answer'] = '1000'
        with self.assertRaises(ValueError):
            task.split_records(train, test)


class GateAndScoreTests(unittest.TestCase):
    def test_small_cohort_gate_boundaries(self):
        s = {'minimum_ser': 2, 'minimum_diligent': 2, 'minimum_total_labeled': 12}
        self.assertFalse(task.common.support_gate({'SER': [0], 'DILIGENT': list(range(14))}, s))
        self.assertFalse(task.common.support_gate({'SER': [0, 1], 'DILIGENT': list(range(9))}, s))
        self.assertTrue(task.common.support_gate({'SER': [0, 1], 'DILIGENT': list(range(10))}, s))

    def test_paired_repairs_harms_and_denominator(self):
        pairs = [(False, True), (False, True), (True, False), (True, True), (False, False)]
        rows = [{'qid': str(i), 'baseline': {'correct': b}, 'neg_vnat': {'correct': s}}
                for i, (b, s) in enumerate(pairs)]
        r = task.paired_summary(rows)
        self.assertEqual((r['baseline_correct'], r['neg_vnat_correct'], r['repairs'], r['harms']), (2, 3, 2, 1))
        self.assertAlmostEqual(r['accuracy_delta'], .2)
        self.assertEqual(r['n'], 5)
        self.assertEqual(r['exact_mcnemar_two_sided_p'], 1.)

    def test_generation_cannot_be_reallocated(self):
        with tempfile.TemporaryDirectory() as directory:
            task.allocate(Path(directory), 'construction', 'q', 'config')
            with self.assertRaises(RuntimeError):
                task.allocate(Path(directory), 'construction', 'q', 'config')

    def test_vector_sign_and_intervention(self):
        import torch
        keep = {'SER': ['s1', 's2'], 'DILIGENT': ['d1', 'd2']}
        residuals = {'s1': torch.tensor([3., 1.]), 's2': torch.tensor([5., 1.]),
                     'd1': torch.tensor([0., 1.]), 'd2': torch.tensor([0., 1.])}
        v = task.common.fit_direction(residuals, keep)
        self.assertTrue(torch.equal(v, torch.tensor([1., 0.])))
        h = torch.zeros(1, 4, 2)
        shifted = task.common.edit_output((h, 'cache'), v, -2.)
        self.assertEqual(shifted[1], 'cache')
        self.assertTrue(torch.equal(shifted[0][0, :, 0], torch.full((4,), -2.)))


if __name__ == '__main__':
    unittest.main()
