from __future__ import annotations

import unittest
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformer_lens import HookedTransformer, HookedTransformerConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (
    assert_prefix_identity,
    capture_recipient_paths,
    condition_record,
    construct_neutral_paragraphs,
    direction_same_norm,
    load_config,
    mean_answer_log_likelihood,
    random_same_norm,
    source_head_z,
    project_head_z,
    self_patch_max_logit_diff,
    source_contribution,
)


class Cycle12RoutingTests(unittest.TestCase):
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
        row = pattern[0, :, 4]
        head_z = source_head_z(row, value[0], source)
        self.assertTrue(
            torch.allclose(project_head_z(head_z, w_o), expected, atol=1e-5, rtol=1e-5)
        )

    def test_random_control_is_deterministic_and_norm_matched(self) -> None:
        reference = torch.arange(1, 9, dtype=torch.float32)
        first = random_same_norm(reference, 9, "utilization", "qid", 12)
        second = random_same_norm(reference, 9, "utilization", "qid", 12)
        self.assertTrue(torch.equal(first, second))
        self.assertAlmostEqual(float(first.norm()), float(reference.norm()), places=5)

    def test_same_norm_control_obeys_zero_and_degeneracy_rules(self) -> None:
        zero = torch.zeros(8)
        direction = torch.arange(1, 9, dtype=torch.float32)
        self.assertTrue(torch.equal(direction_same_norm(zero, direction), zero))
        with self.assertRaisesRegex(ValueError, "degenerate"):
            direction_same_norm(direction, zero)

    def test_tiny_gqa_model_accepts_cycle12_capture_hooks(self) -> None:
        cfg = HookedTransformerConfig(
            n_layers=2,
            d_model=8,
            n_ctx=16,
            d_head=4,
            n_heads=2,
            n_key_value_heads=1,
            d_mlp=16,
            d_vocab=32,
            act_fn="relu",
            normalization_type="RMS",
            positional_embedding_type="rotary",
            rotary_dim=4,
            device="cpu",
        )
        model = HookedTransformer(cfg)
        captured = capture_recipient_paths(
            model,
            [1, 2, 3, 4],
            3,
            {"support": [0, 1]},
            {"support": [0, 1]},
        )
        self.assertEqual(tuple(captured["contributions"]["support"].shape), (2, 8))
        self.assertEqual(tuple(captured["states"]["support"].shape), (2, 2, 8))
        self.assertEqual(self_patch_max_logit_diff(model, [1, 2, 3, 4], 3), 0.0)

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
