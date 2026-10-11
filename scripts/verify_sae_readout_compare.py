"""Replay the full paired bootstrap independently with SciPy midranks."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def auc(score, y):
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(score)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs/figures"
    report = json.loads((out / "sae_readout_compare.json").read_text())
    preflight = json.loads((root / "logs/cycle39_sae_compare_preflight.json").read_text())
    for name, meta in preflight["inputs"].items():
        assert digest(root / name) == meta["sha256"], name
    for name, sha in report["provenance"]["inputs_sha256"].items():
        assert digest(root / name) == sha, name
    assert digest(root / "sae_readout_compare.py") == report["provenance"]["script_sha256"]
    path = out / report["provenance"]["bootstrap_file"]
    assert digest(path) == report["provenance"]["bootstrap_sha256"]
    frozen = np.load(path)
    sae = json.loads((root / "outputs/fast_l12_refusal_independent.json").read_text())
    bundle = torch.load(root / "outputs/load_modulation_finedose_n200_resid.pt", map_location="cpu", weights_only=True)
    index = {(r["qid"], int(r["k"])): i for i, r in enumerate(bundle["rows"])}
    rows = sae["rows"]
    assert len(index) == len(rows) == 800
    assert set(index) == {(r["qid"], int(r["k"])) for r in rows}
    idx = [index[(r["qid"], int(r["k"]))] for r in rows]
    assert report["layer"] == 12
    h = bundle["resid"][12].double()
    scores_ser = (bundle["projections"]["nat"]["dot"][12].double() / torch.linalg.vector_norm(h, dim=-1)).numpy()[idx]
    scores_sae = np.array([r["score"] for r in rows])
    y = np.array([int(r["label"] == "LAZY") for r in rows])
    qids = sorted({r["qid"] for r in rows})
    assert len(qids) == 200 and y.sum() == 228
    groups = {q: np.array([i for i, r in enumerate(rows) if r["qid"] == q]) for q in qids}
    assert all(len(v) == 4 for v in groups.values())
    point_ser, point_sae = auc(scores_ser, y), auc(scores_sae, y)
    np.testing.assert_allclose([point_ser, point_sae, point_ser - point_sae],
        [report["ser_direction"]["auroc"], report["sae_nine_feature"]["auroc"], report["difference_ser_minus_sae"]["point"]], atol=1e-12, rtol=0)
    assert report["bootstrap"]["seed"] == 20260726 and report["bootstrap"]["n_requested"] == 10000
    rng = np.random.default_rng(20260726)
    paired = []
    for _ in range(10000):
        selected = rng.choice(qids, size=len(qids), replace=True)
        take = np.concatenate([groups[q] for q in selected])
        a, b = auc(scores_ser[take], y[take]), auc(scores_sae[take], y[take])
        if np.isfinite(a) and np.isfinite(b):
            paired.append((a, b))
    pairs = np.asarray(paired)
    arrays = [pairs[:, 0], pairs[:, 1], pairs[:, 0] - pairs[:, 1]]
    assert len(pairs) == report["bootstrap"]["n_valid"] == 10000
    for values, key, saved in zip(arrays, ["ser_direction", "sae_nine_feature", "difference_ser_minus_sae"], ["ser", "sae", "difference"]):
        np.testing.assert_allclose(values, frozen[saved], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.quantile(values, [0.025, 0.975]), report[key]["ci95"], atol=1e-12, rtol=0)
    old = sae["primary_metric"]["bootstrap"]
    np.testing.assert_allclose(report["sae_nine_feature"]["ci95"], [old["ci95_low"], old["ci95_high"]], atol=1e-12, rtol=0)
    figure = json.loads((out / "signal_organization_values.json").read_text())
    assert figure["panel_a"]["ser"][1] == point_ser
    assert figure["panel_a"]["sae"][1] == point_sae
    assert figure["panel_b"]["counts"] == [27, 28, 1, 2]
    assert figure["panel_c"]["n_questions"] == 150
    for name, sha in figure["inputs_sha256"].items():
        assert digest(root / name) == sha, name
    assert digest(root / "fig_organization.py") == figure["script_sha256"]
    paths = ["sae_readout_compare.json", "sae_readout_compare_bootstrap.npz", "signal_organization_values.json", "signal_organization.pdf", "signal_organization.png"]
    verification = {"status": "PASS", "rows": 800, "questions": 200, "paired_bootstrap_draws_verified": len(pairs),
                    "bootstrap_scalar_checks": 3 * len(pairs), "historical_sae_point_and_interval_reproduced": True,
                    "sources_unchanged": True, "figure_points_match_comparison": True, "model_calls": 0,
                    "method": "SciPy midranks and rng.choice replay independent of analysis functions; same Codex author.",
                    "artifacts": {p: {"bytes": (out / p).stat().st_size, "sha256": digest(out / p)} for p in paths}}
    (root / "logs/cycle39_sae_compare_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
