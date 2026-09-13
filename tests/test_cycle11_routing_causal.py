from __future__ import annotations

import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.cycle11_routing_common import (
    assert_prefix_identity,
    condition_record,
    construct_neutral_paragraphs,
    load_config,
    mean_answer_log_likelihood,
    random_same_norm,
    source_contribution,
    stratified_token_sample,
)


class Cycle11RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()
        cls.tokenizer = AutoTokenizer.from_pretrained(
            Path(cls.config["model"]["snapshot_path"]), local_files_only=True
        )

    def test_grouped_query_source_contribution_matches_explicit_formula(self) -> None:
        generator = torch.Generator().manual_seed(4)
        scores = torch.randn(1, 4, 5, 5, generator=generator)
        pattern = scores.softmax(dim=-1)
        value = torch.randn(1, 5, 2, 3, generator=generator)
        w_o = torch.randn(4, 3, 6, generator=generator)
        source = [0, 2, 3]
        actual = source_contribution(pattern, value, w_o, source, recipient=4)
        expanded = value.repeat_interleave(2, dim=2)
        expected = torch.zeros(6)
        for head in range(4):
            for token in source:
                expected += pattern[0, head, 4, token] * (
                    expanded[0, token, head] @ w_o[head]
                )
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_stratified_mask_is_deterministic_and_balanced(self) -> None:
        strata = [list(range(0, 8)), list(range(10, 18)), list(range(20, 28)), list(range(30, 38))]
        first = stratified_token_sample(strata, 18, 11, "qid")
        second = stratified_token_sample(strata, 18, 11, "qid")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 18)
        counts = [sum(token in stratum for token in first) for stratum in strata]
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_random_control_is_deterministic_and_norm_matched(self) -> None:
        reference = torch.arange(1, 9, dtype=torch.float32)
        first = random_same_norm(reference, 9, "qid", 12)
        second = random_same_norm(reference, 9, "qid", 12)
        self.assertTrue(torch.equal(first, second))
        self.assertAlmostEqual(float(first.norm()), float(reference.norm()), places=5)

    def test_mean_answer_log_likelihood_indexes_prompt_boundary(self) -> None:
        logits = torch.zeros(1, 5, 7)
        logits[0, 2, 4] = 3
        logits[0, 3, 5] = 2
        score = mean_answer_log_likelihood(logits, 3, [4, 5])
        expected = torch.stack(
            [logits[0, 2].log_softmax(-1)[4], logits[0, 3].log_softmax(-1)[5]]
        ).mean()
        self.assertTrue(torch.equal(score, expected))

    def test_real_tokenizer_prefix_and_neutral_position_contract(self) -> None:
        support = [
            {
                "official_idx": 2,
                "title": "Support",
                "paragraph_text": "The bridge fact identifies the correct city and answer.",
                "is_supporting": True,
            }
        ]
        distractors = [
            {
                "official_idx": 10 + index,
                "title": f"Distractor {index}",
                "paragraph_text": (
                    "This unrelated paragraph contains ordinary descriptive background "
                    "material with no answer evidence. " * 4
                ).strip(),
                "is_supporting": False,
            }
            for index in range(4)
        ]
        question = "Which answer follows from the bridge fact?"
        answer = "the correct answer"
        clean = condition_record(self.tokenizer, support, question, answer)
        hard = condition_record(self.tokenizer, [*support, *distractors], question, answer)
        filler, _ = construct_neutral_paragraphs(
            self.tokenizer,
            support,
            question,
            answer,
            int(hard["recipient"]),
            self.config["conditions"]["neutral_vocabulary"],
            int(self.config["conditions"]["neutral_seed"]),
            "synthetic-qid",
            paragraph_count=4,
        )
        neutral = condition_record(self.tokenizer, filler, question, answer)
        self.assertEqual(hard["recipient"], neutral["recipient"])
        self.assertEqual(
            assert_prefix_identity(clean, hard, "last_support_content_token"),
            assert_prefix_identity(clean, neutral, "last_support_content_token"),
        )


if __name__ == "__main__":
    unittest.main()
