"""Guard tests for Cycle 40 (hooks, statistics, cohorts). CPU only."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lazymode.rebuttal import stats as S  # noqa: E402
from lazymode.rebuttal.cohorts import FILLER_SENTENCE  # noqa: E402
from lazymode.rebuttal.hf_engine import ablate, steer  # noqa: E402


class _Layer(torch.nn.Module):
    def forward(self, x):
        return (x,)


class _Inner(torch.nn.Module):
    def __init__(self, n=3, d=8):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer() for _ in range(n)])
        self.embed_tokens = torch.nn.Identity()


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()


def test_steer_adds_alpha_v_at_target_layer_only():
    m = _Model()
    v = torch.zeros(8)
    v[0] = 1.0
    x = torch.zeros(2, 5, 8)
    with steer(m, 1, v, 3.0):
        y1 = m.model.layers[1](x)[0]
        y0 = m.model.layers[0](x)[0]
    assert torch.allclose(y1[..., 0], torch.full((2, 5), 3.0))
    assert torch.count_nonzero(y0) == 0
    assert torch.count_nonzero(m.model.layers[1](x)[0]) == 0  # hook removed


def test_ablate_removes_projection_everywhere():
    m = _Model()
    v = torch.randn(8)
    x = torch.randn(2, 5, 8)
    with ablate(m, v):
        for L in m.model.layers:
            y = L(x)[0]
            assert torch.allclose(y @ (v / v.norm()), torch.zeros(2, 5), atol=1e-5)


def test_auroc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float)
    y = rng.random(200) < 0.3
    assert abs(S.auroc(s, y) - roc_auc_score(y, s)) < 1e-12


def test_mcnemar_exact_known_values():
    assert S.mcnemar_exact(0, 0) == 1.0
    assert abs(S.mcnemar_exact(27, 10) - 0.0076) < 5e-4  # paper RQ3 transition counts
    assert abs(S.mcnemar_exact(60, 0) - 1.7e-18) < 1e-18


def test_filler_sentence_is_verbatim_original():
    src = (ROOT / "scripts/context_length_control_generate.py").read_text()
    body = re.search(r"NEUTRAL_SENTENCE\s*=\s*\((.*?)\)", src, re.S).group(1)
    original = "".join(re.findall(r'"([^"]*)"', body))
    assert original == FILLER_SENTENCE


def test_cohorts_disjoint_and_length_matched():
    c = ROOT / "outputs/rebuttal_cycle40/cohorts"
    if not (c / "manifest.json").exists():
        return
    e1 = json.loads((c / "e1.json").read_text())
    e3 = json.loads((c / "e3.json").read_text())
    disc = json.loads((c / "e7_discovery.json").read_text())
    ids = [set(i["qid"] for i in x) for x in (e1, e3, disc)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    from lazymode.data import load_musique
    llama_disc = {it.qid for it in load_musique(split="dev", min_hop=3, max_items=200, seed=0)}
    assert not (ids[0] & llama_disc)
    for it in e1:
        cs = it["conditions"]
        assert abs(cs["filler4"]["n_tok"] - cs["rel4"]["n_tok"]) <= 12
        assert abs(cs["offtopic4"]["n_tok"] - cs["rel4"]["n_tok"]) <= 12
        assert max(x["n_tok"] for x in cs.values()) <= 1788
    assert [sum(1 for i in e1 if i["hop"] == h) for h in (2, 3, 4)] == [60, 60, 60]
