"""Render Figure 4 from archived evidence and the matched 800-row comparison.

python fig_organization.py --compare outputs/figures/sae_readout_compare.json
No inference or fitting. Outputs default to outputs/figures/signal_organization.*.
Discovery SER is leave-one-out; discovery SAE is nested five-fold OOF.
Only the second cohort is a matched frozen-score comparison.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sae_readout_compare import sha256

C_SER = "#D55E00"
C_SER_MOD = "#F2A672"
C_SAE = "#56B4E9"
C_PREFIX = "#8C8C8C"


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--compare", type=Path, default=Path("outputs/figures/sae_readout_compare.json"))
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out if args.out.is_absolute() else root / args.out
    cmp_path = args.compare if args.compare.is_absolute() else root / args.compare
    sources = {}

    def read(name):
        p = root / name
        sources[str(name)] = sha256(p)
        return json.loads(p.read_text())

    disc = read("outputs/natural_ser_auroc_validation.json")["extraction_set"]["loo_dim"]
    scan = read("outputs/fast_l12_refusal_scan.json")
    independent = read("outputs/fast_l12_refusal_independent.json")["primary_metric"]
    if cmp_path.exists():
        cmp_ = json.loads(cmp_path.read_text())
        sources[str(args.compare)] = sha256(cmp_path)
        if cmp_["cohort"]["rows"] != 800 or cmp_["cohort"]["questions"] != 200 or cmp_["cohort"]["missing_rows"] != 0:
            raise ValueError("Figure (a) requires the complete matched second cohort")
        ser_second, sae_second = cmp_["ser_direction"], cmp_["sae_nine_feature"]
    else:
        print("note: matched comparison not found; second-cohort SER point omitted")
        ser_second = None
        sae_second = {"auroc": independent["roc_auc"], "ci95": [independent["bootstrap"]["ci95_low"], independent["bootstrap"]["ci95_high"]]}

    # Panel (b) counts the saved phrase-detector union, not a fresh semantic label.
    phrase_paths = ["outputs/causal_test_natural_E2.jsonl", "outputs/control_e2_natural_deconf_L12.jsonl",
                    "outputs/causal_test_v_lm_e_E2.jsonl", "outputs/control_e2_forcedV2_L12.jsonl"]
    vals = []
    for name in phrase_paths:
        p = root / name
        sources[name] = sha256(p)
        rows = [r for r in map(json.loads, p.read_text().splitlines()) if float(r["alpha"]) == 4.0]
        if len(rows) != 30:
            raise ValueError(f"Expected 30 alpha=4 records in {name}")
        vals.append(sum(bool(r["is_refusal"]) or bool(r["is_evasion"]) for r in rows))
    if vals != [27, 28, 1, 2]:
        raise ValueError(f"Saved phrase counts differ from the supplied figure: {vals}")
    push = read("outputs/load_modulation_finedose_analysis.json")
    if push["n_pairs"] != 150 or push["k_max"] != 4 or push["k_min"] != 0:
        raise ValueError("Panel (c) must use the original 150-question k=0 to 4 cohort")
    means = [push["dod_vs_random_L12"][k]["mean"] for k in ("nat", "deconf")]
    ses = [push["dod_vs_random_L12"][k]["sem"] for k in ("nat", "deconf")]

    mpl.rcParams.update({"font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.05), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1.0, 0.85]})
    ax = axes[0]
    x = np.array([0, 1])
    ser = [disc["auroc"], ser_second["auroc"] if ser_second else None]
    ser_ci = [disc["bootstrap_ci95"], ser_second["ci95"] if ser_second else None]
    sae = [scan["primary_metric"]["value"], sae_second["auroc"]]
    sae_ci = [None, sae_second["ci95"]]
    off = 0.13
    for xi, v, ci in zip(x - off, ser, ser_ci):
        if v is None:
            continue
        if ci is not None:
            ax.vlines(xi, *ci, color=C_SER, lw=1.2)
        ax.plot(xi, v, "o", color=C_SER, ms=4.5)
        ax.text(xi - 0.06, v, f"{v:.3f}", ha="right", va="center", fontsize=7.5, color=C_SER)
    for xi, v, ci in zip(x + off, sae, sae_ci):
        if ci is not None:
            ax.vlines(xi, *ci, color=C_SAE, lw=1.2)
        ax.plot(xi, v, "s", color=C_SAE, ms=4.5)
        ax.text(xi + 0.06, v, f"{v:.3f}", ha="left", va="center", fontsize=7.5, color="#2B7FB0")
    ax.axhline(0.5, color="#999999", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Discovery\n(200 responses)", "Second cohort\n(800 conditions)"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("AUROC for SER")
    ax.set_title("(a) Reading SER", loc="left")
    ax.plot([], [], "o", color=C_SER, ms=4, label="SER direction")
    ax.plot([], [], "s", color=C_SAE, ms=4, label="Sparse features")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0.1)
    style(ax)

    ax = axes[1]
    labels = ["SER\ndirection", "PCs\nremoved", "Prefix\n1", "Prefix\n2"]
    ax.bar(range(4), vals, color=[C_SER, C_SER_MOD, C_PREFIX, C_PREFIX], width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.6, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, 34)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel("Prompts with phrase (of 30)")
    ax.set_title(r"(b) Steering, $\alpha=4$", loc="left")
    style(ax)

    ax = axes[2]
    for i, (mean, se, color) in enumerate(zip(means, ses, [C_SER, C_SER_MOD])):
        ax.bar(i, mean, color=color, width=0.55)
        ax.vlines(i, mean - 1.976 * se, mean + 1.976 * se, color="#333333", lw=0.9)
        ax.text(i, max(mean + 1.976 * se, 0) + 0.0006, f"{mean:+.5f}".replace("-", "\u2212"),
                ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["SER\ndirection", "PCs\nremoved"], fontsize=7)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.004, 0.019)
    ax.set_ylabel("Push minus random")
    ax.set_title("(c) Distractor push", loc="left")
    style(ax)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"signal_organization.{ext}", dpi=300)
    plt.close(fig)
    plotted = {"panel_a": {"ser": ser, "ser_ci95": ser_ci, "sae": sae, "sae_ci95": sae_ci,
                           "discovery_protocols": {"ser": "leave-one-out DiM", "sae": "nested five-fold OOF"},
                           "second_cohort_conditions": 800, "second_cohort_questions": 200},
               "panel_b": {"counts": vals, "n_prompts": 30, "alpha": 4, "label": "saved refusal-or-evasion phrase flags"},
               "panel_c": {"means": means, "sem": ses, "interval_multiplier": 1.976, "n_questions": 150},
               "inputs_sha256": sources, "script_sha256": sha256(__file__)}
    (out / "signal_organization_values.json").write_text(json.dumps(plotted, indent=2, allow_nan=False) + "\n")
    print("wrote", out / "signal_organization.pdf", "and PNG/values JSON")


if __name__ == "__main__":
    main()
