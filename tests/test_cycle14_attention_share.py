"""Independent arithmetic and failure checks for the scientific measurement."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.measure_cycle14_attention_share import (
    SCRIPT, ROOT, capture_fingerprint, document_metrics, validate_capture_lineage,
)


class AttentionShareTest(unittest.TestCase):
    def test_length_normalization_and_head_order(self):
        # Doc A has one token, B two; the last token is outside documents.
        a = np.array([[.6, .1, .1, .2], [.05, .3, .3, .35]])
        docs = [{"content_token_indices": [0], "is_supporting": True},
                {"content_token_indices": [1, 2], "is_supporting": False}]
        m = document_metrics(a, docs)
        expected = ((.6 + .05) / 2) / (((.6 + .05) / 2) + ((.2 + .6) / 4))
        self.assertAlmostEqual(m["gold_share"], expected)
        self.assertAlmostEqual(m["raw_gold_mass"], .325)
        self.assertAlmostEqual(m["raw_document_mass"], .725)
        self.assertAlmostEqual(m["mean_head_gold_share"], (.6 / .7 + .05 / .35) / 2)
        self.assertNotAlmostEqual(m["gold_share"], m["mean_head_gold_share"])

    def test_gold_only_identity(self):
        docs = [{"content_token_indices": [0], "is_supporting": True},
                {"content_token_indices": [1, 2], "is_supporting": True}]
        m = document_metrics(np.array([[.2, .1, .3, .4]]), docs)
        self.assertAlmostEqual(m["gold_share"], 1)
        self.assertAlmostEqual(m["raw_gold_mass"], .6)
        self.assertAlmostEqual(m["min_gold_document_share"], .5)

    def test_invalid_spans_and_attention_stop(self):
        a = np.array([[.2, .3, .5]])
        for docs in ([{"content_token_indices": [], "is_supporting": True}],
                     [{"content_token_indices": [3], "is_supporting": True}],
                     [{"content_token_indices": [0, 1], "is_supporting": True},
                      {"content_token_indices": [1], "is_supporting": False}]):
            with self.assertRaises(ValueError):
                document_metrics(a, docs)
        with self.assertRaises(ValueError):
            document_metrics(np.array([[float("nan")]]), [{"content_token_indices": [0], "is_supporting": True}])


    def test_changed_capture_or_loader_rejected(self):
        source = SCRIPT.read_text()
        common = (ROOT / "scripts/cycle12_routing_common.py").read_text()
        good = capture_fingerprint(source, common)
        changed_capture = capture_fingerprint(source.replace("stop_at_layer=max(layers) + 1", "stop_at_layer=max(layers)"), common)
        changed_loader = capture_fingerprint(source, common + "\n# changed loader\n")
        self.assertNotEqual(good, changed_capture)
        self.assertNotEqual(good, changed_loader)
        for fingerprint in (changed_capture, changed_loader):
            with patch("scripts.measure_cycle14_attention_share.committed_capture_fingerprint", return_value=fingerprint):
                with self.assertRaises(ValueError):
                    validate_capture_lineage({"code_commit": "a" * 40})
        with patch("scripts.measure_cycle14_attention_share.committed_capture_fingerprint", return_value=good):
            validate_capture_lineage({"code_commit": "a" * 40})


if __name__ == "__main__":
    unittest.main()
