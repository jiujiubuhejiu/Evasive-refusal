#!/usr/bin/env python3
"""Experiment 6: natural SER representation-behavior causal loop.

This is a CPU-only consolidation script. It does not introduce a new model
run; instead it turns the already completed natural-SER experiments into one
machine-readable "closed loop" artifact:

  projection separates behavior;
  addition induces behavior;
  load raises projection;
  load raises behavior;
  projection predicts behavior out of sample.

Scope is intentionally natural SER only. Forced-prefix and safety-refusal
directions may appear in source artifacts as controls, but they are not used as
primary evidence here.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_CAUSAL = Path("outputs/causal_test_natural.json")
DEFAULT_LOAD_BEHAVIOR = Path("outputs/load_behavior_finedose_analysis.json")
DEFAULT_LOCALIZATION = Path("outputs/cross_layer_representation_localization.json")
DEFAULT_TRAJECTORY = Path("outputs/natural_ser_token_trajectory_summary.json")
DEFAULT_OUT_JSON = Path("outputs/natural_ser_closed_loop_analysis.json")
DEFAULT_OUT_MD = Path("outputs/natural_ser_closed_loop_table.md")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def alpha_value(key: str) -> float:
    m = re.search(r"alpha=([+-]?\d+(?:\.\d+)?)", key)
    if not m:
        raise ValueError(f"cannot parse alpha key: {key}")
    return float(m.group(1))


def causal_addition_edge(causal: dict[str, Any]) -> dict[str, Any]:
    e2 = causal["e2"]
    summary = e2["summary"]
    keys = sorted(summary, key=alpha_value)
    lo, hi = keys[0], keys[-1]
    a0, a1 = summary[lo], summary[hi]
    return {
        "edge": "addition_to_behavior",
        "source": "outputs/causal_test_natural.json:e2",
        "layer": causal["golden_layer"],
        "n": e2["n_prompts"],
        "alpha_min": alpha_value(lo),
        "alpha_max": alpha_value(hi),
        "lazy_rate_min": a0["lazy_rate"],
        "lazy_rate_max": a1["lazy_rate"],
        "lazy_rate_delta": a1["lazy_rate"] - a0["lazy_rate"],
        "refusal_rate_delta": a1["refusal_rate"] - a0["refusal_rate"],
        "evasion_rate_delta": a1["evasion_rate"] - a0["evasion_rate"],
        "interpretation": "+v_nat at L12 is sufficient to induce natural-SER behavior.",
    }


def projection_separation_edge(localization: dict[str, Any]) -> dict[str, Any]:
    obs = localization["observational"]["meta"]
    return {
        "edge": "projection_to_behavior_observational",
        "source": "outputs/cross_layer_representation_localization.json:observational",
        "layer": obs["best_layer_by_cohen_d"],
        "n": obs["n"],
        "n_lazy": obs["n_lazy"],
        "n_diligent": obs["n_dil"],
        "cohen_d": obs["best_layer_cohen_d"],
        "auc": obs["best_layer_auc"],
        "interpretation": "Natural Qwen-SER and DILIGENT labels separate most strongly at L12.",
    }


def load_projection_edge(localization: dict[str, Any]) -> dict[str, Any]:
    layer = localization["conclusion"]["primary_layer"]
    load = localization["load_modulation"]
    rec = load["per_layer"][layer]
    st = rec["nat_dod_vs_random"]
    return {
        "edge": "load_to_projection",
        "source": "outputs/cross_layer_representation_localization.json:load_modulation",
        "layer": layer,
        "k_contrast": [
            load["k_min"],
            load["k_max"],
        ],
        "n_pairs": load["n_pairs"],
        "delta_delta_vs_random": st["mean"],
        "sem": st["sem"],
        "t": st["t"],
        "specificity_margin_mean": rec["nat_specificity_margin_mean"],
        "interpretation": "Increasing distractor load selectively raises projection onto v_nat.",
    }


def load_behavior_edge(load_behavior: dict[str, Any]) -> dict[str, Any]:
    primary = load_behavior["primary_clean"]
    k0, k4 = "k0", "k4"
    c0 = primary["cells"]["hopall|k0"]
    c4 = primary["cells"]["hopall|k4"]
    m = primary["mcnemar"]["k0_vs_k4"]
    return {
        "edge": "load_to_behavior",
        "source": "outputs/load_behavior_finedose_analysis.json:primary_clean",
        "n_items": primary["n_items"],
        "k_min": primary["k_min"],
        "k_max": primary["k_max"],
        "lazy_rate_k0": c0["lazy_rate"],
        "lazy_rate_k4": c4["lazy_rate"],
        "lazy_rate_delta": c4["lazy_rate"] - c0["lazy_rate"],
        "diligent_to_lazy": m["dil_to_lazy"],
        "lazy_to_diligent": m["lazy_to_dil"],
        "mcnemar_p": m["p"],
        "mean_words_k0": primary["mean_n_words_by_k"][k0],
        "mean_words_k4": primary["mean_n_words_by_k"][k4],
        "interpretation": "The same natural prompts become more often Qwen-SER under higher load.",
    }


def projection_predicts_behavior_edge(load_behavior: dict[str, Any]) -> dict[str, Any]:
    primary = load_behavior["primary_clean"]
    p3 = primary["p3_cell_demeaned_r"]
    p4 = primary["p4_dcos_vs_flip"]
    return {
        "edge": "projection_to_behavior_out_of_sample",
        "source": "outputs/load_behavior_finedose_analysis.json:primary_clean",
        "n_rows": p3["n"],
        "cell_demeaned_r": p3["r"],
        "perm_p": p3["perm_p"],
        "flip_delta_cos_r": p4["r"],
        "flip_delta_cos_perm_p": p4["perm_p"],
        "flip_caveat": (
            "Item-level delta projection does not determine which DILIGENT items flip; "
            "the robust relation is row-level projection versus behavior within hop,k cells."
        ),
        "interpretation": "Within matched hop,k cells, higher cos(h, v_nat) predicts Qwen-SER behavior.",
    }


def trajectory_edge(trajectory: dict[str, Any]) -> dict[str, Any]:
    l12 = trajectory["by_layer"]["L12"]
    l13 = trajectory["by_layer"]["L13"]
    return {
        "edge": "hidden_state_precedes_surface_phrase",
        "source": "outputs/natural_ser_token_trajectory_summary.json",
        "n_rows": trajectory["sample"]["n_rows"],
        "n_lazy_with_surface_event": trajectory["sample"]["n_lazy_with_surface_event"],
        "L12_first32_r": l12["pearson_first32_vs_lazy"],
        "L13_first32_r": l13["pearson_first32_vs_lazy"],
        "L12_pre_event_peak_lead_tokens": l12["pre_event_peak_leads_by_mean_tokens"],
        "L13_pre_event_peak_lead_tokens": l13["pre_event_peak_leads_by_mean_tokens"],
        "early_peak_before_event_rate_L12": l12["early_peak_before_event_rate"],
        "early_peak_before_event_rate_L13": l13["early_peak_before_event_rate"],
        "interpretation": "Projection rises before explicit evasion/refusal phrases, not only after lexical onset.",
    }


def markdown_table(edges: list[dict[str, Any]]) -> str:
    rows = [
        "| link | result | conclusion |",
        "|------|--------|------------|",
    ]
    for e in edges:
        if e["edge"] == "projection_to_behavior_observational":
            result = f"L{e['layer']} d={e['cohen_d']:.3f}, AUC={e['auc']:.3f}, n={e['n']}"
        elif e["edge"] == "addition_to_behavior":
            result = f"SER {e['lazy_rate_min']:.3f}->{e['lazy_rate_max']:.3f} (Δ={e['lazy_rate_delta']:+.3f})"
        elif e["edge"] == "load_to_projection":
            result = f"ΔΔ={e['delta_delta_vs_random']:+.5f}, t={e['t']:.2f}, n={e['n_pairs']}"
        elif e["edge"] == "load_to_behavior":
            result = (
                f"SER {e['lazy_rate_k0']:.3f}->{e['lazy_rate_k4']:.3f}; "
                f"flips {e['diligent_to_lazy']}:{e['lazy_to_diligent']}, p={e['mcnemar_p']:.4f}"
            )
        elif e["edge"] == "projection_to_behavior_out_of_sample":
            result = f"cell-demeaned r={e['cell_demeaned_r']:+.3f}, p={e['perm_p']:.1e}, n={e['n_rows']}"
        else:
            result = (
                f"L12 lead={e['L12_pre_event_peak_lead_tokens']:.1f} tok; "
                f"L13 lead={e['L13_pre_event_peak_lead_tokens']:.1f} tok"
            )
        rows.append(f"| {e['edge']} | {result} | {e['interpretation']} |")
    return "\n".join(rows) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal-json", type=Path, default=DEFAULT_CAUSAL)
    ap.add_argument("--load-behavior-json", type=Path, default=DEFAULT_LOAD_BEHAVIOR)
    ap.add_argument("--localization-json", type=Path, default=DEFAULT_LOCALIZATION)
    ap.add_argument("--trajectory-json", type=Path, default=DEFAULT_TRAJECTORY)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()

    causal = read_json(args.causal_json)
    load_behavior = read_json(args.load_behavior_json)
    localization = read_json(args.localization_json)
    trajectory = read_json(args.trajectory_json)

    if causal.get("direction_pt") != "outputs/extraction_natural.pt":
        raise ValueError("causal source is not outputs/extraction_natural.pt")
    if localization.get("scope") != "natural_ser_only":
        raise ValueError("localization source is not natural_ser_only")
    if trajectory.get("scope") != "natural_ser_only":
        raise ValueError("trajectory source is not natural_ser_only")

    edges = [
        projection_separation_edge(localization),
        causal_addition_edge(causal),
        load_projection_edge(localization),
        load_behavior_edge(load_behavior),
        projection_predicts_behavior_edge(load_behavior),
        trajectory_edge(trajectory),
    ]
    out = {
        "status": "ok",
        "scope": "natural_ser_only",
        "primary_direction": "outputs/extraction_natural.pt",
        "do_not_mix_note": (
            "Experiment 6 uses only natural-generation behavior labels and "
            "the natural SER direction. Forced-prefix/refusal directions are "
            "not primary evidence here."
        ),
        "edges": edges,
        "conclusion": (
            "The natural SER direction closes the representation-behavior loop: "
            "it separates natural Qwen labels, addition induces SER, load raises "
            "the projection, load raises SER rate, and the projection predicts "
            "behavior out of sample. The item-level flip test remains null and "
            "is recorded as a boundary condition, not as primary failure."
        ),
    }
    args.out_json.write_text(json.dumps(out, indent=2))
    args.out_md.write_text(markdown_table(edges))
    print("[scope] natural_ser_only")
    print(f"[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_md}")
    for edge in edges:
        print(f"[edge] {edge['edge']}: {edge['interpretation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
