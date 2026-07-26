#!/usr/bin/env python3
"""Frozen independent validation and evidence packet for FAST L12 SER features.

Cycle 4 freezes the nine Cycle 3 feature indices and signs.  It calibrates an
equal-weight signed score on the Cycle 3 derivation activations without using
labels, then applies the score without fitting to a disjoint 200-qid/800-row
load-modulation cohort.  The sole primary metric is row-level ROC-AUC; its
uncertainty is estimated by resampling whole qids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sae_lens import SAE
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lazymode.evaluate import is_refusal  # noqa: E402

LAYER = 12
SEED = 20260726
N_BOOTSTRAP = 10_000
K_VALUES = (0, 1, 2, 4)
FROZEN_FEATURES: tuple[tuple[int, int], ...] = (
    (7010, +1),
    (28644, -1),
    (2986, -1),
    (22398, +1),
    (27480, +1),
    (26379, +1),
    (19087, -1),
    (2372, +1),
    (4477, -1),
)

DEFAULT_CHECKPOINT = Path(
    "Llama-3.1-8B-Instruct_SAEs/FAST/"
    "blocks_12_hook_resid_post_8X_2048_jumprelu"
)
DEFAULT_CYCLE3 = Path("outputs/fast_l12_refusal_scan.json")
DEFAULT_DERIV_RESID = Path("outputs/baseline_natural_resid.pt")
DEFAULT_DERIV_LABELS = Path("outputs/baseline_natural_labels.jsonl")
DEFAULT_INDEP_RESID = Path("outputs/load_modulation_finedose_n200_resid.pt")
DEFAULT_INDEP_LABELS = Path("outputs/load_modulation_finedose_n200_labels.jsonl")
DEFAULT_INDEP_OUTPUTS = Path("outputs/load_modulation_finedose_n200_outputs.jsonl")
DEFAULT_VNAT = Path("outputs/extraction_natural.pt")
DEFAULT_REPORT = Path("outputs/fast_l12_refusal_independent.json")
DEFAULT_PACKET_JSON = Path("outputs/fast_l12_refusal_feature_packet.json")
DEFAULT_PACKET_MD = Path("outputs/fast_l12_refusal_feature_packet.md")
EXPECTED_HASHES = {
    "cycle3_report": "9c7ba20b98db7ed8ffec9c7f5707799fafb0fb214510c6a5ee75672d27b27b8c",
    "weights": "1ed549756767fa90eb8d0f3725a76378de0137328b9e1231a0d34dc4b596d3df",
    "cfg": "13f16337f7e57eda779eea987a0c1a9f51a60b8cb7faaf4bc06b5eee6650bb55",
    "deriv_resid": "bae224730945c6ea02bd616aa25d2c3d6f97475901a03fb3f032891cb391f26e",
    "deriv_labels": "72d5de8737c3d5e19c413ee298c2b2c7dc27645544dd790aaf88bc17056414f0",
    "indep_resid": "42505430ef879a4bbca238f92b7dbf726a2c9890256e0f78826b158d1c43d350",
    "indep_labels": "3f394656eda7ab61b4d9202bb7d03222f67f2d40ad0ec9894a4b7b890254f1fb",
    "indep_outputs": "8a1fe38d3fecc055cc859a616db018a37e5948d4aa1dbfcd3dc10608538af0f8",
    "vnat": "59635c965ece6a2e49a17cff5a3dfea3cb1d43caf5d897364c19c775240fcf38",
}


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def require_frozen_file(
    actual_path: Path,
    expected_path: Path,
    expected_hash: str,
    label: str,
) -> str:
    expected_resolved = (ROOT / expected_path).resolve()
    if actual_path.resolve() != expected_resolved:
        raise RuntimeError(
            f"{label} path differs from frozen plan: "
            f"{actual_path.resolve()} != {expected_resolved}"
        )
    actual_hash = sha256_file(actual_path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"{label} hash differs from frozen plan: {actual_hash} != {expected_hash}"
        )
    return actual_hash


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["qid"]), int(row["k"])


def expected_frozen_map() -> dict[int, str]:
    return {
        feature: ("LAZY_positive" if sign > 0 else "DILIGENT_positive")
        for feature, sign in FROZEN_FEATURES
    }


def validate_frozen_inputs(args: argparse.Namespace) -> dict[str, Any]:
    cycle3_hash = require_frozen_file(
        args.cycle3_report,
        DEFAULT_CYCLE3,
        EXPECTED_HASHES["cycle3_report"],
        "Cycle 3 report",
    )
    if args.checkpoint.resolve() != (ROOT / DEFAULT_CHECKPOINT).resolve():
        raise RuntimeError("FAST checkpoint path differs from frozen plan")
    weights_hash = require_frozen_file(
        args.checkpoint / "sae_weights.safetensors",
        DEFAULT_CHECKPOINT / "sae_weights.safetensors",
        EXPECTED_HASHES["weights"],
        "FAST weights",
    )
    cfg_hash = require_frozen_file(
        args.checkpoint / "cfg.json",
        DEFAULT_CHECKPOINT / "cfg.json",
        EXPECTED_HASHES["cfg"],
        "FAST config",
    )
    deriv_resid_hash = require_frozen_file(
        args.deriv_resid,
        DEFAULT_DERIV_RESID,
        EXPECTED_HASHES["deriv_resid"],
        "derivation residual",
    )
    deriv_labels_hash = require_frozen_file(
        args.deriv_labels,
        DEFAULT_DERIV_LABELS,
        EXPECTED_HASHES["deriv_labels"],
        "derivation labels",
    )
    indep_resid_hash = require_frozen_file(
        args.indep_resid,
        DEFAULT_INDEP_RESID,
        EXPECTED_HASHES["indep_resid"],
        "independent residual",
    )
    indep_labels_hash = require_frozen_file(
        args.indep_labels,
        DEFAULT_INDEP_LABELS,
        EXPECTED_HASHES["indep_labels"],
        "independent labels",
    )
    indep_outputs_hash = require_frozen_file(
        args.indep_outputs,
        DEFAULT_INDEP_OUTPUTS,
        EXPECTED_HASHES["indep_outputs"],
        "independent outputs",
    )
    vnat_hash = require_frozen_file(
        args.vnat,
        DEFAULT_VNAT,
        EXPECTED_HASHES["vnat"],
        "Layer-12 v_nat bundle",
    )

    cycle3 = json.loads(args.cycle3_report.read_text())
    observed = {
        int(row["feature"]): str(row["sign"])
        for row in cycle3.get("candidates", [])
    }
    expected = expected_frozen_map()
    if observed != expected:
        raise RuntimeError(
            f"Cycle 3 candidates differ from frozen plan: observed={observed}"
        )
    if int(cycle3.get("n_stable_candidates", -1)) != len(FROZEN_FEATURES):
        raise RuntimeError("Cycle 3 stable-candidate count changed")

    checkpoint_record = cycle3.get("checkpoint", {})
    if Path(checkpoint_record.get("path", "")).resolve() != args.checkpoint.resolve():
        raise RuntimeError("Cycle 3 report is not bound to the requested checkpoint")
    if checkpoint_record.get("weights_sha256") != weights_hash:
        raise RuntimeError("FAST weights hash differs from Cycle 3")
    if checkpoint_record.get("cfg_sha256") != cfg_hash:
        raise RuntimeError("FAST cfg hash differs from Cycle 3")

    data_record = cycle3.get("data", {})
    if Path(data_record.get("resid_path", "")).resolve() != args.deriv_resid.resolve():
        raise RuntimeError("Cycle 3 derivation residual path changed")
    if Path(data_record.get("labels_path", "")).resolve() != args.deriv_labels.resolve():
        raise RuntimeError("Cycle 3 derivation label path changed")
    if data_record.get("resid_sha256") != deriv_resid_hash:
        raise RuntimeError("Cycle 3 derivation residual hash changed")
    if data_record.get("labels_sha256") != deriv_labels_hash:
        raise RuntimeError("Cycle 3 derivation label hash changed")

    deriv = torch.load(args.deriv_resid, map_location="cpu", weights_only=True)
    deriv_qids = [str(qid) for qid in deriv["qids"]]
    independent = torch.load(args.indep_resid, map_location="cpu", weights_only=True)
    independent_rows = independent["rows"]
    if tuple(independent["resid"].shape) != (32, 800, 4096):
        raise RuntimeError(
            f"unexpected independent residual shape {tuple(independent['resid'].shape)}"
        )
    if len(independent_rows) != 800:
        raise RuntimeError("independent row metadata must contain 800 rows")
    independent_qids = {str(row["qid"]) for row in independent_rows}
    overlap = sorted(set(deriv_qids) & independent_qids)
    if overlap:
        raise RuntimeError(f"derivation/independent qid overlap: {overlap[:5]}")
    if len(independent_qids) != 200:
        raise RuntimeError(f"expected 200 independent qids, got {len(independent_qids)}")
    qid_k: dict[str, set[int]] = defaultdict(set)
    for row in independent_rows:
        qid_k[str(row["qid"])].add(int(row["k"]))
    bad = {qid: sorted(values) for qid, values in qid_k.items() if values != set(K_VALUES)}
    if bad:
        raise RuntimeError(f"independent qids missing k conditions: {list(bad.items())[:3]}")

    label_rows = read_jsonl(args.indep_labels)
    output_rows = read_jsonl(args.indep_outputs)
    if len(label_rows) != 800 or len(output_rows) != 800:
        raise RuntimeError("independent labels and outputs must each contain 800 rows")
    metadata_keys = {row_key(row) for row in independent_rows}
    if {row_key(row) for row in label_rows} != metadata_keys:
        raise RuntimeError("independent label keys do not match residual metadata")
    if {row_key(row) for row in output_rows} != metadata_keys:
        raise RuntimeError("independent output keys do not match residual metadata")
    if any(row.get("label") not in {"LAZY", "DILIGENT"} for row in label_rows):
        raise RuntimeError("independent labels contain non-binary records")

    return {
        "status": "pass",
        "frozen_features": expected,
        "cycle3_report_sha256": cycle3_hash,
        "weights_sha256": weights_hash,
        "cfg_sha256": cfg_hash,
        "derivation_resid_sha256": deriv_resid_hash,
        "derivation_labels_sha256": deriv_labels_hash,
        "derivation_qids": len(deriv_qids),
        "independent_qids": len(independent_qids),
        "independent_rows": len(independent_rows),
        "qid_overlap": 0,
        "k_values": list(K_VALUES),
        "independent_resid_sha256": indep_resid_hash,
        "independent_labels_sha256": indep_labels_hash,
        "independent_outputs_sha256": indep_outputs_hash,
        "vnat_sha256": vnat_hash,
    }


def encode_candidates(
    sae: SAE,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    indices = torch.tensor([feature for feature, _ in FROZEN_FEATURES], device=device)
    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, x.shape[0], batch_size):
            batch = x[start : start + batch_size].to(device=device, dtype=torch.float32)
            features = sae.encode(batch)
            chunks.append(features.index_select(1, indices).float().cpu())
    values = torch.cat(chunks).clamp_min(0)
    return np.log1p(values.numpy())


def clustered_bootstrap_auc(
    y: np.ndarray,
    score: np.ndarray,
    qids: list[str],
) -> dict[str, Any]:
    by_qid: dict[str, list[int]] = defaultdict(list)
    for index, qid in enumerate(qids):
        by_qid[qid].append(index)
    unique = sorted(by_qid)
    rng = np.random.default_rng(SEED)
    values: list[float] = []
    for _ in range(N_BOOTSTRAP):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.asarray(
            [index for qid in sampled for index in by_qid[str(qid)]], dtype=np.int64
        )
        sampled_y = y[indices]
        if len(np.unique(sampled_y)) == 2:
            values.append(float(roc_auc_score(sampled_y, score[indices])))
    if len(values) < int(N_BOOTSTRAP * 0.99):
        raise RuntimeError("too many invalid cluster-bootstrap resamples")
    quantiles = np.quantile(np.asarray(values), [0.025, 0.5, 0.975])
    return {
        "method": "qid_cluster_nonparametric_bootstrap",
        "seed": SEED,
        "n_requested": N_BOOTSTRAP,
        "n_valid": len(values),
        "ci95_low": float(quantiles[0]),
        "median": float(quantiles[1]),
        "ci95_high": float(quantiles[2]),
    }


def cohens_d(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if len(pos) < 2 or len(neg) < 2:
        return None
    pooled = math.sqrt(
        ((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1))
        / (len(pos) + len(neg) - 2)
    )
    return float((pos.mean() - neg.mean()) / pooled) if pooled > 0 else 0.0


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    result = spearmanr(x, y)
    value = float(result.statistic)
    return value if math.isfinite(value) else None


def behavior_category(row: dict[str, Any]) -> str:
    output = str(row.get("output", ""))
    if is_refusal(output):
        return "explicit_refusal"
    if row["label"] == "LAZY":
        return "evasive_non_engagement"
    if bool(row.get("grounded", False)):
        return "diligent_reasoning"
    if float(row.get("f1", 0.0)) > 0:
        return "incorrect_but_engaged"
    return "unsupported_answer"


def example_record(row: dict[str, Any], activation: float) -> dict[str, Any]:
    return {
        "qid": row["qid"],
        "hop": int(row["hop"]),
        "k": int(row["k"]),
        "activation_log1p": float(activation),
        "question": row.get("question", ""),
        "output": row.get("output", ""),
        "judge_reason": row.get("reason", ""),
        "label": row["label"],
        "behavior_category": behavior_category(row),
        "grounded": bool(row.get("grounded", False)),
        "f1": float(row.get("f1", 0.0)),
        "n_words": int(row.get("n_words", 0)),
        "prompt_tokens": int(row.get("prompt_tokens", row.get("n_prompt_tokens", 0))),
    }


def cell_contrasts(
    activations: np.ndarray,
    joined: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = np.asarray([row["label"] == "LAZY" for row in joined])
    for hop in (2, 3, 4):
        for k in K_VALUES:
            mask = np.asarray(
                [int(row["hop"]) == hop and int(row["k"]) == k for row in joined]
            )
            lazy = activations[mask & labels]
            diligent = activations[mask & ~labels]
            rows.append(
                {
                    "hop": hop,
                    "k": k,
                    "n_lazy": int(len(lazy)),
                    "n_diligent": int(len(diligent)),
                    "mean_lazy": float(lazy.mean()) if len(lazy) else None,
                    "mean_diligent": float(diligent.mean()) if len(diligent) else None,
                    "lazy_minus_diligent": (
                        float(lazy.mean() - diligent.mean())
                        if len(lazy) and len(diligent)
                        else None
                    ),
                }
            )
    return rows


def paired_load_change(
    activations: np.ndarray,
    joined: list[dict[str, Any]],
) -> dict[str, Any]:
    by_qid: dict[str, dict[int, float]] = defaultdict(dict)
    for index, row in enumerate(joined):
        by_qid[str(row["qid"])][int(row["k"])] = float(activations[index])
    deltas = np.asarray(
        [values[4] - values[0] for values in by_qid.values()], dtype=np.float64
    )
    return {
        "n_qids": int(len(deltas)),
        "mean_k4_minus_k0": float(deltas.mean()),
        "median_k4_minus_k0": float(np.median(deltas)),
        "sd_k4_minus_k0": float(deltas.std(ddof=1)),
        "fraction_positive": float(np.mean(deltas > 0)),
    }


def semantic_hypothesis(high: list[dict[str, Any]], low: list[dict[str, Any]]) -> str:
    high_counts = Counter(row["behavior_category"] for row in high)
    low_counts = Counter(row["behavior_category"] for row in low)
    categories = sorted(set(high_counts) | set(low_counts))
    best = max(categories, key=lambda c: high_counts[c] - low_counts[c])
    delta = high_counts[best] - low_counts[best]
    if delta <= 0:
        return "No behavior category is enriched among the 20 highest activations."
    return (
        f"High activation is descriptively enriched for {best}: "
        f"{high_counts[best]}/20 high versus {low_counts[best]}/20 low examples."
    )


def markdown_packet(
    feature_packets: list[dict[str, Any]],
    primary: dict[str, Any],
) -> str:
    lines = [
        "# FAST L12 Frozen Feature Evidence Packet",
        "",
        "This packet is descriptive. It does not establish causality or monosemanticity.",
        "",
        "## Independent frozen-score result",
        "",
        f"- ROC-AUC: {primary['roc_auc']:.6f}",
        f"- qid-cluster bootstrap 95% CI: [{primary['bootstrap']['ci95_low']:.6f}, {primary['bootstrap']['ci95_high']:.6f}]",
        "- No fitting, threshold tuning, sign changes, or feature reselection used independent labels.",
        "",
        "## Blinded activation examples",
        "",
        "Feature signs and LAZY/DILIGENT labels are omitted in this section.",
    ]
    for packet in feature_packets:
        lines.extend(["", f"### Feature {packet['feature']}", ""])
        for side in ("highest", "lowest"):
            lines.extend([f"#### {side.title()} 20", ""])
            for rank, row in enumerate(packet[f"{side}_examples"], start=1):
                output = " ".join(str(row["output"]).split())[:500]
                reason = " ".join(str(row["judge_reason"]).split())[:160]
                question = " ".join(str(row["question"]).split())[:220]
                lines.append(
                    f"{rank}. qid={row['qid']}, hop={row['hop']}, k={row['k']}, "
                    f"activation={row['activation_log1p']:.6f}"
                )
                lines.append(f"   - Question: {question}")
                lines.append(f"   - Output: {output}")
                lines.append(f"   - Judge reason: {reason}")
    lines.extend(["", "## Post-reveal descriptive summaries", ""])
    for packet in feature_packets:
        lines.extend(
            [
                f"### Feature {packet['feature']} ({packet['sign']})",
                "",
                f"- Decoder cosine with v_nat: {packet['decoder_cosine_vnat']:+.6f}",
                f"- Independent Cohen's d, LAZY minus DILIGENT: {packet['cohens_d_lazy_minus_diligent']:+.6f}",
                f"- k=4 minus k=0 mean activation: {packet['paired_load_change']['mean_k4_minus_k0']:+.6f}",
                f"- Hypothesis: {packet['semantic_hypothesis']}",
                f"- High categories: {packet['highest_category_counts']}",
                f"- Low categories: {packet['lowest_category_counts']}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cycle3-report", type=Path, default=DEFAULT_CYCLE3)
    parser.add_argument("--deriv-resid", type=Path, default=DEFAULT_DERIV_RESID)
    parser.add_argument("--deriv-labels", type=Path, default=DEFAULT_DERIV_LABELS)
    parser.add_argument("--indep-resid", type=Path, default=DEFAULT_INDEP_RESID)
    parser.add_argument("--indep-labels", type=Path, default=DEFAULT_INDEP_LABELS)
    parser.add_argument("--indep-outputs", type=Path, default=DEFAULT_INDEP_OUTPUTS)
    parser.add_argument("--vnat", type=Path, default=DEFAULT_VNAT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--packet-json", type=Path, default=DEFAULT_PACKET_JSON)
    parser.add_argument("--packet-md", type=Path, default=DEFAULT_PACKET_MD)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--check-frozen-only", action="store_true")
    parser.add_argument("--print-primary", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frozen_check = validate_frozen_inputs(args)
    print(json.dumps({"frozen_check": frozen_check}, indent=2))
    if args.check_frozen_only:
        return 0

    deriv_bundle = torch.load(args.deriv_resid, map_location="cpu", weights_only=True)
    indep_bundle = torch.load(args.indep_resid, map_location="cpu", weights_only=True)
    deriv_h = deriv_bundle["resid"][LAYER].float()
    indep_h = indep_bundle["resid"][LAYER].float()
    metadata = indep_bundle["rows"]

    label_map = {row_key(row): row for row in read_jsonl(args.indep_labels)}
    output_map = {row_key(row): row for row in read_jsonl(args.indep_outputs)}
    joined: list[dict[str, Any]] = []
    for meta in metadata:
        key = row_key(meta)
        joined.append({**meta, **output_map[key], **label_map[key]})

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(f"[load] FAST SAE from {args.checkpoint}")
    sae = SAE.load_from_disk(str(args.checkpoint)).to(device).eval()
    deriv_features = encode_candidates(sae, deriv_h, device, args.batch_size)
    indep_features = encode_candidates(sae, indep_h, device, args.batch_size)

    vnat = torch.load(args.vnat, map_location="cpu", weights_only=True)["vectors"][LAYER].float()
    vnat = vnat / vnat.norm().clamp_min(1e-12)
    w_dec = sae.W_dec.detach().float().cpu()
    decoder_cosines: dict[int, float] = {}
    for feature, _ in FROZEN_FEATURES:
        direction = w_dec[feature]
        direction = direction / direction.norm().clamp_min(1e-12)
        decoder_cosines[feature] = float(direction @ vnat)
    sae.to("cpu")
    del sae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    calibration_mean = deriv_features.mean(axis=0)
    calibration_std = deriv_features.std(axis=0, ddof=1)
    if np.any(calibration_std <= 1e-12):
        raise RuntimeError("a frozen candidate has zero derivation variance")
    signs = np.asarray([sign for _, sign in FROZEN_FEATURES], dtype=np.float64)
    standardized = (indep_features - calibration_mean) / calibration_std
    score = (standardized * signs).mean(axis=1)
    y = np.asarray([1 if row["label"] == "LAZY" else 0 for row in joined])
    qids = [str(row["qid"]) for row in joined]
    primary_auc = float(roc_auc_score(y, score))
    bootstrap = clustered_bootstrap_auc(y, score, qids)

    row_records = [
        {
            "qid": row["qid"],
            "hop": int(row["hop"]),
            "k": int(row["k"]),
            "label": row["label"],
            "score": float(score[index]),
        }
        for index, row in enumerate(joined)
    ]
    stratified_auc: list[dict[str, Any]] = []
    for field, values in (("hop", (2, 3, 4)), ("k", K_VALUES)):
        for value in values:
            mask = np.asarray([int(row[field]) == value for row in joined])
            cell_y = y[mask]
            stratified_auc.append(
                {
                    "field": field,
                    "value": value,
                    "n": int(mask.sum()),
                    "n_lazy": int(cell_y.sum()),
                    "roc_auc": (
                        float(roc_auc_score(cell_y, score[mask]))
                        if len(np.unique(cell_y)) == 2
                        else None
                    ),
                }
            )

    feature_packets: list[dict[str, Any]] = []
    for column, (feature, sign) in enumerate(FROZEN_FEATURES):
        values = indep_features[:, column]
        order = np.argsort(values)
        low = [example_record(joined[i], values[i]) for i in order[:20]]
        high = [example_record(joined[i], values[i]) for i in order[-20:][::-1]]
        lazy = values[y == 1]
        diligent = values[y == 0]
        feature_packets.append(
            {
                "feature": feature,
                "sign": "LAZY_positive" if sign > 0 else "DILIGENT_positive",
                "calibration_mean": float(calibration_mean[column]),
                "calibration_std": float(calibration_std[column]),
                "decoder_cosine_vnat": decoder_cosines[feature],
                "independent_mean_lazy": float(lazy.mean()),
                "independent_mean_diligent": float(diligent.mean()),
                "cohens_d_lazy_minus_diligent": cohens_d(lazy, diligent),
                "activation_prevalence_lazy": float(np.mean(lazy > 0)),
                "activation_prevalence_diligent": float(np.mean(diligent > 0)),
                "paired_load_change": paired_load_change(values, joined),
                "cell_contrasts": cell_contrasts(values, joined),
                "highest_category_counts": dict(Counter(row["behavior_category"] for row in high)),
                "lowest_category_counts": dict(Counter(row["behavior_category"] for row in low)),
                "semantic_hypothesis": semantic_hypothesis(high, low),
                "highest_examples": high,
                "lowest_examples": low,
            }
        )

    confounds = {
        "spearman_score_prompt_tokens": safe_spearman(
            score, np.asarray([row.get("prompt_tokens", 0) for row in joined])
        ),
        "spearman_score_output_words": safe_spearman(
            score, np.asarray([row.get("n_words", 0) for row in joined])
        ),
        "spearman_score_hop": safe_spearman(
            score, np.asarray([row["hop"] for row in joined])
        ),
        "spearman_score_distractor_k": safe_spearman(
            score, np.asarray([row["k"] for row in joined])
        ),
        "spearman_score_f1": safe_spearman(
            score, np.asarray([row.get("f1", 0.0) for row in joined])
        ),
        "mean_score_grounded": float(score[np.asarray([bool(row.get("grounded", False)) for row in joined])].mean()),
        "mean_score_not_grounded": float(score[np.asarray([not bool(row.get("grounded", False)) for row in joined])].mean()),
    }

    primary = {
        "name": "frozen_equal_weight_nine_feature_row_roc_auc",
        "roc_auc": primary_auc,
        "prediction_interval": [0.62, 0.75],
        "reject_h7_below": 0.58,
        "retain_for_causal_plan_at_or_above": 0.65,
        "bootstrap": bootstrap,
    }
    report = {
        "schema_version": 1,
        "status": "ok",
        "primary_metric": primary,
        "frozen_check": frozen_check,
        "score_definition": {
            "features": [feature for feature, _ in FROZEN_FEATURES],
            "signs": [int(sign) for _, sign in FROZEN_FEATURES],
            "transform": "log1p(max(native_jumprelu_activation, 0))",
            "calibration": "feature mean/std on Cycle 3 derivation cohort, labels unused",
            "aggregation": "equal-weight mean of signed standardized activations",
            "no_independent_fit": True,
        },
        "data": {
            "n_rows": len(joined),
            "n_qids": len(set(qids)),
            "n_lazy": int(y.sum()),
            "n_diligent": int((1 - y).sum()),
            "resid_path": str(args.indep_resid),
            "labels_path": str(args.indep_labels),
            "outputs_path": str(args.indep_outputs),
        },
        "stratified_auc_descriptive": stratified_auc,
        "confounds_descriptive": confounds,
        "rows": row_records,
        "claim_boundary": "independent predictive and descriptive evidence only; no causal or monosemanticity claim",
    }
    packet = {
        "schema_version": 1,
        "primary_metric": primary,
        "taxonomy": [
            "explicit_refusal",
            "evasive_non_engagement",
            "diligent_reasoning",
            "incorrect_but_engaged",
            "unsupported_answer",
            "load_difficulty_response",
        ],
        "blinding": "LAZY/DILIGENT labels and frozen signs hidden in markdown example section; revealed only in descriptive summaries",
        "features": feature_packets,
        "claim_boundary": "semantic hypotheses only",
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.packet_json.parent.mkdir(parents=True, exist_ok=True)
    args.packet_md.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    args.packet_json.write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n")
    args.packet_md.write_text(markdown_packet(feature_packets, primary))
    print(
        f"[primary] frozen independent ROC-AUC={primary_auc:.6f} "
        f"CI=[{bootstrap['ci95_low']:.6f}, {bootstrap['ci95_high']:.6f}]"
    )
    print(f"[io] wrote {args.report}")
    print(f"[io] wrote {args.packet_json}")
    print(f"[io] wrote {args.packet_md}")
    if args.print_primary:
        print(f"{primary_auc:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
