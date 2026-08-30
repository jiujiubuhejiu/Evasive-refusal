from __future__ import annotations

import unittest

import numpy as np

from scripts.analyze_selective_cycle11_availability import (
    standardized_mean_difference,
    summarize_rows,
    synthetic_rows,
)
from scripts.cycle11_availability_contract import (
    PreparationOnlyError,
    load_config,
    require_real_execution_unlock,
    validate_preparation_contract,
)
from scripts.extract_selective_cycle11_finalq import (
    final_overlapping_token_index,
    locate_question_span,
)
from scripts.sanity_check_selective_cycle11_prefix import evaluate_prefix_pair


CONFIG = "configs/selective_disengagement_cycle11_availability.yaml"


class Cycle11PreparationTests(unittest.TestCase):
    def test_contract_is_preparation_only(self) -> None:
        config = load_config(__import__("pathlib").Path(CONFIG))
        validate_preparation_contract(config)
        with self.assertRaises(PreparationOnlyError):
            require_real_execution_unlock(config)

    def test_shared_prefix_hash_and_states(self) -> None:
        k0_ids = np.asarray([1, 2, 3, 4, 8])
        k4_ids = np.asarray([1, 2, 3, 4, 9, 10, 8])
        k0_states = np.zeros((3, 5, 4), dtype=np.float32)
        k4_states = np.ones((3, 7, 4), dtype=np.float32)
        k4_states[:, :4] = k0_states[:, :4]
        result = evaluate_prefix_pair(
            k0_token_ids=k0_ids,
            k4_token_ids=k4_ids,
            k0_states=k0_states,
            k4_states=k4_states,
            support_end_exclusive=4,
            tolerance=1.0e-5,
        )
        self.assertTrue(result["pass"])
        self.assertEqual(result["hidden_max_abs_diff"], 0.0)

    def test_final_question_token_is_last_overlap(self) -> None:
        prompt = "Context: x\n\nQuestion: who won?<assistant>"
        question = "who won?"
        start, end = locate_question_span(prompt, question)
        offsets = [(index, index + 1) for index in range(len(prompt))]
        self.assertEqual(
            final_overlapping_token_index(offsets, question_start=start, question_end=end),
            end - 1,
        )

    def test_synthetic_statistics_never_authorize_science(self) -> None:
        result = summarize_rows(
            synthetic_rows(), margin=0.25, resamples=100, confidence=0.95, seed=20260830
        )
        self.assertEqual(result["scientific_decision"], "NOT_AUTHORIZED_PREPARATION_ONLY")
        self.assertGreater(result["ruf_minus_pof_mean"], 0.0)

    def test_standardized_difference_sign(self) -> None:
        left = np.asarray([0.2, 0.4, 0.6])
        right = np.asarray([0.1, 0.2, 0.3])
        self.assertGreater(standardized_mean_difference(left, right), 0.0)


if __name__ == "__main__":
    unittest.main()
