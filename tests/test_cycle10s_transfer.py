"""Boundary tests for the authorized singleton contrast transfer."""
from copy import deepcopy
import unittest
import torch

from scripts import cycle10s_gsm8k_to_aime24 as task


class TransferTests(unittest.TestCase):
    def test_single_positive_permitted_and_sign_preserved(self):
        zero = torch.zeros(2048)
        pos = zero.clone()
        pos[0] = 4.
        residuals = {'s': pos, 'd1': zero, 'd2': zero.clone()}
        vector = task.checked_direction(residuals, {'SER': ['s'], 'DILIGENT': ['d1', 'd2']})
        expected = zero.clone()
        expected[0] = 1.
        self.assertTrue(torch.equal(vector, expected))
        shifted = task.common.edit_output((torch.zeros(1, 3, 2048), 'cache'), vector, -2.)
        self.assertTrue(torch.equal(shifted[0][0, :, 0], torch.full((3,), -2.)))
        self.assertEqual(shifted[1], 'cache')

    def test_empty_class_cannot_be_waived(self):
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            task.checked_direction({'d': torch.zeros(2048)}, {'SER': [], 'DILIGENT': ['d']})

    def test_nonfinite_zero_and_wrong_dimension_rejected(self):
        keep = {'SER': ['s'], 'DILIGENT': ['d']}
        for value in (torch.zeros(2048), torch.full((2048,), float('nan')), torch.ones(4096)):
            with self.subTest(shape=value.shape), self.assertRaises(ValueError):
                task.checked_direction({'s': value, 'd': torch.zeros(2048)}, keep)

    def test_model_hook_and_position_compatibility(self):
        c, _ = task.config()
        source = task.common.yaml.safe_load(task.Path(c['construction']['source_config']).read_text())
        task.compatible(source, c)
        for section, key, value in [('subject', 'revision', 'other'), ('direction', 'layer_index_zero_based', 13),
                                    ('construction', 'activation_position', 'last_generated_token')]:
            bad = deepcopy(c)
            bad[section][key] = value
            with self.assertRaises(ValueError):
                task.compatible(source, bad)

    def test_normalized_cross_dataset_overlap_rejected(self):
        def record(qid, problem):
            return {'qid': qid, 'problem': problem,
                    'fingerprint': task.common.text_sha(task.common.norm_problem(problem))}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            task.disjoint([record('gsm_a', 'Count  boxes')], [record('aime_b', ' Count\nboxes ')])
        task.disjoint([record('gsm_a', 'Count boxes')], [record('aime_b', 'Count triangles')])

    def test_paired_complete_denominator_and_harms(self):
        rows = [{'qid': str(i), 'baseline': {'correct': i < 10},
                 'neg_vnat': {'correct': 1 <= i < 13}} for i in range(23)]
        result = task.pilot.paired_summary(rows)
        self.assertEqual((result['n'], result['baseline_correct'], result['neg_vnat_correct']), (23, 10, 12))
        self.assertEqual((result['repairs'], result['harms']), (3, 1))
        self.assertAlmostEqual(result['accuracy_delta'], 2/23)


if __name__ == '__main__':
    unittest.main()
