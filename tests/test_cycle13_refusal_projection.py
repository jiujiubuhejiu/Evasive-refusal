"""Synthetic-only checks; never open real cohort activations or fit directions."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_cycle13_refusal_projection import assignments, calibrate, main, select_threshold


class ProjectionTests(unittest.TestCase):
    def test_pending_approval_stops_before_loading_any_vectors(self):
        cfg = {"output_root": "outputs/cycle13_refusal_projection", "calibration_approved": False, "sources": {}}
        with patch("sys.argv", ["projection", "calibrate"]), \
             patch("scripts.analyze_cycle13_refusal_projection.load_inputs", return_value=(cfg, {}, {}, {}, {}, {}, {}, {})), \
             patch("scripts.analyze_cycle13_refusal_projection.assignments", return_value=[]), \
             patch("scripts.analyze_cycle13_refusal_projection.vector_bundle") as load_vectors:
            with self.assertRaisesRegex(ValueError, "awaits human approval"):
                main()
            load_vectors.assert_not_called()

    def test_threshold_rounds_up(self):
        for n, k in ((19, 14), (18, 13), (10, 7)):
            result = select_threshold(np.arange(n), .7)
            self.assertEqual(result["required_positive"], k)
            self.assertEqual(result["positive"], k)
            self.assertEqual(result["threshold"], n - k)

    def test_threshold_includes_ties(self):
        result = select_threshold([4, 3, 2, 2, 2], .7)
        self.assertEqual(result["threshold"], 2)
        self.assertEqual(result["positive"], 5)

    def test_rejects_bad_calibration_input(self):
        for scores, sensitivity in (([], .7), ([np.nan], .7), ([[1]], .7), ([1], 0), ([1], 1.1)):
            with self.subTest(scores=scores, sensitivity=sensitivity):
                with self.assertRaises(ValueError):
                    select_threshold(scores, sensitivity)

    def test_assignments_exclude_ruf_twins_and_ignore_label_values(self):
        labels = {q: {"u_ref": True} for q in ("a", "b", "c", "d", "e")}
        harmful = {q: {"h_ref": True} for q in ("h1", "h2", "h3")}
        split = {"A": ["a"], "B": ["b"]}
        cfg = {"evaluation_assignment_seed": 20260915}
        rows = assignments(cfg, labels, harmful, split)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({r["qid"] for r in rows}), 8)
        for row in rows:
            self.assertNotIn(row["qid"], split[row["train_half"]])
        changed_labels = {q: {"u_ref": False} for q in reversed(list(labels))}
        changed_harmful = {q: {"h_ref": False} for q in reversed(list(harmful))}
        self.assertEqual(rows, assignments(cfg, changed_labels, changed_harmful, split))

    def test_calibration_reads_training_hard_records_only_and_has_fixed_signs(self):
        labels = {q: {"a_hard_record_id": f"{q}:hard", "u_record_id": "DO_NOT_READ"} for q in ("a", "b")}
        metadata = {f"{q}:hard": {"qid": q, "domain": "a_hard", "record_id": f"{q}:hard"} for q in labels}
        metadata["DO_NOT_READ"] = {"domain": "u_official"}
        cfg = {"score_signs": {"v_RUF": -1, "v_nat": 1}, "minimum_training_sensitivity": .7}
        vectors = {d: {"A": np.array([1., 0.]), "B": np.array([0., 1.])} for d in cfg["score_signs"]}
        seen = []

        def fake_state(row):
            self.assertEqual(row["domain"], "a_hard")
            seen.append(row["record_id"])
            return np.array([2., 3.])

        with patch("scripts.analyze_cycle13_refusal_projection.record_state", side_effect=fake_state):
            result = calibrate(cfg, labels, {"A": ["a"], "B": ["b"]}, metadata, vectors)
        self.assertEqual(seen, ["a:hard", "b:hard", "a:hard", "b:hard"])
        for direction, sign in cfg["score_signs"].items():
            self.assertEqual(result["thresholds"][direction]["A"]["threshold"], sign * 2)
            self.assertEqual(result["thresholds"][direction]["B"]["threshold"], sign * 3)
        self.assertEqual(result["U_H_scores_used"], 0)


if __name__ == "__main__":
    unittest.main()
