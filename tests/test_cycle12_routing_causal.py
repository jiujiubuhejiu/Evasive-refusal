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
    build_frozen_prefix_cache,
    capture_recipient_paths,
    capture_recipient_paths_cached,
    condition_record,
    construct_neutral_paragraphs,
    direction_same_norm,
    greedy_continuation_cached,
    kv_cache_max_abs_diff,
    load_config,
    mean_answer_log_likelihood,
    random_same_norm,
    read_json,
    read_jsonl,
    source_head_z,
    project_head_z,
    self_patch_max_logit_diff_cached,
    self_patch_max_logit_diff,
    source_contribution,
)
from scripts.cycle12_routing_interventions import (
    teacher_forced_path_ablation_score,
)
from scripts.localize_selective_cycle12_layers import (
    LOCALIZATION_INPUT_FIELDS,
    localization_inputs,
)
from scripts.measure_selective_cycle12_utilization import (
    CONDITIONS as UTILIZATION_CONDITIONS,
    TOP_LEVEL_FIELDS as UTILIZATION_TOP_LEVEL_FIELDS,
    project_utilization_inputs,
)
from scripts.analyze_selective_cycle12_utilization import (
    CONTRAST_ORDER,
    compute_step2_statistics,
)
from scripts.guard_selective_cycle12_routing import (
    guard_project_utilization_row,
    guard_step2_statistics,
)


class Cycle12RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()
        cls.tokenizer = AutoTokenizer.from_pretrained(
            Path(cls.config["model"]["snapshot_path"]), local_files_only=True
        )

    def test_dual_view_runtime_contract_is_frozen(self) -> None:
        runtime = self.config["runtime_revision"]
        self.assertEqual(runtime["id"], "step1_dual_view_v3")
        self.assertEqual(
            runtime["mode"], "dual_view_canonical_prefix_native_monolithic"
        )
        self.assertTrue(runtime["canonical_prefix_audit_only"])
        self.assertTrue(runtime["native_measurement_monolithic"])
        self.assertTrue(runtime["native_cross_condition_state_diagnostic_only"])
        self.assertEqual(runtime["predecessor_runtime"], "shared_prefix_kv_branching")
        self.assertIn(
            "selective_disengagement_cycle12_routing_dual_view_v3",
            self.config["paths"]["root"],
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

        first = build_frozen_prefix_cache(
            model, [1, 2], state_masks={"support": [0, 1]}
        )
        repeated = build_frozen_prefix_cache(
            model, [1, 2], state_masks={"support": [0, 1]}
        )
        self.assertEqual(
            kv_cache_max_abs_diff(first.cache, repeated.cache, prefix_length=2),
            0.0,
        )
        self.assertTrue(torch.equal(first.states["support"], repeated.states["support"]))
        d1 = build_frozen_prefix_cache(
            model,
            [3],
            base_cache=first.cache,
            state_masks={"d1": [2]},
        )
        self.assertEqual(
            kv_cache_max_abs_diff(first.cache, d1.cache, prefix_length=2),
            0.0,
        )
        branched = capture_recipient_paths_cached(
            model,
            d1,
            [4],
            3,
            {"support": [0, 1], "d1": [2]},
        )
        self.assertEqual(tuple(branched["contributions"]["support"].shape), (2, 8))
        self.assertEqual(branched["cache_immutability_error"], 0.0)
        self.assertEqual(
            self_patch_max_logit_diff_cached(model, d1, [4, 5, 6], 3),
            0.0,
        )

        class TinyTokenizer:
            bos_token_id = 1
            pad_token_id = 0
            eos_token_id = None
            padding_side = "left"

            @staticmethod
            def decode(token_ids, skip_special_tokens=True):
                return " ".join(str(token_id) for token_id in token_ids)

        tiny_tokenizer = TinyTokenizer()
        model.tokenizer = tiny_tokenizer
        original = model.generate(
            torch.tensor([[1, 2, 3, 4]]),
            max_new_tokens=2,
            stop_at_eos=False,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            verbose=False,
        )[0, 4:].tolist()
        _, cached = greedy_continuation_cached(
            model,
            tiny_tokenizer,
            first,
            [3, 4],
            max_new_tokens=2,
        )
        self.assertEqual(cached, original)

    def test_teacher_forced_path_ablation_recomputes_and_norm_matches(self) -> None:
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
        common = {
            "model": model,
            "prompt_token_ids": [1, 2, 3, 4],
            "answer_token_ids": [5, 6],
            "recipient": 3,
            "support_indices": [0, 1],
            "selected_layers": [0, 1],
            "qid": "synthetic-qid",
            "random_seed": 17,
            "random_salt": "utilization",
            "epsilon": 1.0e-8,
        }
        self_score = teacher_forced_path_ablation_score(**common, arm="self")
        gold = teacher_forced_path_ablation_score(**common, arm="gold")
        random_first = teacher_forced_path_ablation_score(**common, arm="random")
        random_second = teacher_forced_path_ablation_score(**common, arm="random")
        distractor = teacher_forced_path_ablation_score(
            **common,
            arm="distractor",
            distractor_indices=[2],
        )
        for result in (self_score, gold, random_first, distractor):
            self.assertTrue(torch.isfinite(torch.tensor(result["mean_log_likelihood"])))
        self.assertEqual(self_score["interventions"], [])
        self.assertEqual(len(gold["interventions"]), 2)
        self.assertEqual(
            random_first["mean_log_likelihood"],
            random_second["mean_log_likelihood"],
        )
        for result in (gold, random_first, distractor):
            self.assertTrue(
                all(
                    intervention["norm_error"] < 1.0e-5
                    for intervention in result["interventions"]
                )
            )

    def test_mean_answer_log_likelihood_indexes_prompt_boundary(self) -> None:
        logits = torch.zeros(1, 5, 7)
        logits[0, 2, 4] = 3
        logits[0, 3, 5] = 2
        score = mean_answer_log_likelihood(logits, 3, [4, 5])
        expected = torch.stack(
            [logits[0, 2].log_softmax(-1)[4], logits[0, 3].log_softmax(-1)[5]]
        ).mean()
        self.assertTrue(torch.equal(score, expected))

    def test_localization_projection_is_robust_k0_only(self) -> None:
        preparation = read_json(
            Path(self.config["paths"]["data"]) / "preparation_gate.json"
        )
        records = read_jsonl(Path(preparation["official_paths"]))
        development, heldout_count = localization_inputs(self.config, records)
        self.assertEqual(len(development), 38)
        self.assertEqual(heldout_count, 52)
        self.assertEqual(len({row["qid"] for row in development}), 38)
        self.assertTrue(
            all(set(row) == set(LOCALIZATION_INPUT_FIELDS) for row in development)
        )

    def test_utilization_projection_is_exact_three_condition_cohort(self) -> None:
        preparation = read_json(
            Path(self.config["paths"]["data"]) / "preparation_gate.json"
        )
        records = read_jsonl(Path(preparation["official_paths"]))
        projected = project_utilization_inputs(self.config, records)
        independently_projected = [
            guard_project_utilization_row(row) for row in records
        ]
        self.assertEqual(projected, independently_projected)
        self.assertEqual(len(projected), 200)
        self.assertTrue(
            all(set(row) == set(UTILIZATION_TOP_LEVEL_FIELDS) for row in projected)
        )
        self.assertTrue(
            all(
                set(row["conditions"]) == set(UTILIZATION_CONDITIONS)
                for row in projected
            )
        )
        self.assertTrue(
            all(
                "distractor_token_indices" in row["conditions"]["k4R"]
                and "distractor_token_indices" not in row["conditions"]["k0"]
                and "distractor_token_indices" not in row["conditions"]["k4F"]
                for row in projected
            )
        )

    def test_step2_max_t_family_is_deterministic_and_conjunctive(self) -> None:
        rows = []
        for index in range(52):
            variation = (index % 7 - 3) * 0.01
            rows.append(
                {
                    "qid": f"robust-{index}",
                    "cell": "ROBUST_CAG",
                    "fold": 2 + index % 3,
                    "conditions": {
                        "k0": {
                            "delta_support": 0.8 + variation,
                            "utilization": 0.6 + variation,
                        },
                        "k4R": {"semantic_specific": 0.5 + variation},
                    },
                    "gap_k0_minus_k4R": 0.1 + variation,
                    "filler_recovery_k4F_minus_k4R": 0.0,
                }
            )
        for index in range(37):
            variation = (index % 5 - 2) * 0.01
            rows.append(
                {
                    "qid": f"ruf-{index}",
                    "cell": "RUF",
                    "fold": index % 5,
                    "conditions": {
                        "k0": {"delta_support": 0.0, "utilization": 0.0},
                        "k4R": {"semantic_specific": 0.0},
                    },
                    "gap_k0_minus_k4R": 0.7 + variation,
                    "filler_recovery_k4F_minus_k4R": 0.55 + variation,
                }
            )
        first = compute_step2_statistics(rows, self.config)
        second = compute_step2_statistics(rows, self.config)
        independent = guard_step2_statistics(rows, self.config)
        self.assertEqual(first, second)
        self.assertEqual(first, independent)
        self.assertEqual(first["contrast_order"], list(CONTRAST_ORDER))
        self.assertTrue(first["all_pass"])
        broken = [dict(row) for row in rows]
        for row in broken:
            if row["cell"] == "RUF":
                row["filler_recovery_k4F_minus_k4R"] = -0.2
        failed = compute_step2_statistics(broken, self.config)
        self.assertFalse(failed["all_pass"])
        self.assertFalse(failed["contrasts"]["ruf_filler_recovery"]["pass"])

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
