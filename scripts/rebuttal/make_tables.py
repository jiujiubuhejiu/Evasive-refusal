#!/usr/bin/env python3
"""Render every Cycle 40 results table from outputs/rebuttal_cycle40/reports/*.json into markdown.

  python scripts/rebuttal/make_tables.py > docs/experiments/cycle40_tables.md
No number in the tables is typed by hand.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "outputs/rebuttal_cycle40/reports"


def L(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def ci(c, scale=1.0, nd=3):
    return f"[{c[0] * scale:.{nd}f}, {c[1] * scale:.{nd}f}]"


def cond_label(c):
    if c == "base":
        return "no steering"
    d, a = c.split("|")
    return f"{d}, α = {float(a):+g}"


def pv(p):
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


out = []
w = out.append

e0 = L("e0")
w("### E0 — host reproduction anchor\n")
w("| Quantity | Historical | This host |\n|---|---:|---:|")
w(f"| cos(refit direction, frozen v_nat) | 1 | {e0['cos_refit_vs_frozen']:.5f} |")
w(f"| raw direction norm | 0.4235 | {e0['raw_norm']:.4f} |")
w(f"| discovery Cohen d | 1.5405 | {e0['cohen_d']:.4f} |")
w(f"| discovery AUROC (dot) | 0.8586 | {e0['auroc_dot']:.4f} |")
jr = e0["judge_reproduction"]
w(f"| judge relabel of the 200 original responses | 65 SER / 135 | {jr['agree']}/{jr['n']} identical (κ={jr['kappa']:.2f}) |")
rg = e0["regenerated_judged"]
w(f"| regenerated responses: exact text / label agreement | — | {e0['exact_text_reproduction']}/200 / {rg['agree_with_original_labels']}/200 |")
w(f"| regenerated SER rate | 32.5% | {pct(rg['ser_rate_regenerated'])}% |\n")

e1 = L("e1")
w("### E1 — unified 180-question cohort (Llama-3.1-8B, greedy)\n")
w("| Context | Prompt tokens | SER % | Δ vs k0 (to SER/back, p) | Answer match % | Push − random (t) | AUROC within |")
w("|---|---:|---:|---|---:|---|---:|")
for c in ["k0", "rel4", "hard4", "easy4", "offtopic4", "shuf4", "filler4"]:
    if c == "k0":
        dv, pu = "—", "—"
    else:
        x = e1["contrasts_vs_k0"][c]
        dv = f"{x['diff_pts']:+.1f} ({x['to_1']}/{x['to_0']}, {pv(x['p_mcnemar'])})"
        p = e1["push_vs_k0"][c]["push_minus_random"]
        pu = f"{p['mean']:+.4f} ({p['t']:.1f})"
    w(f"| {c} | {e1['prompt_tokens_mean'][c]:.0f} | {pct(e1['ser_rate'][c])} | {dv} | {pct(e1['answer_match'][c])} | {pu} | {e1['auroc_within_condition'][c]:.3f} |")
x = e1["primary_rel4_vs_filler4"]
a = e1["primary_auroc_pooled"]
w(f"\nPrimary: rel4 − filler4 = {x['diff_pts']:+.1f} points ({x['to_1']} to SER, {x['to_0']} back, p = {pv(x['p_mcnemar'])}); pooled AUROC {a['auroc']:.3f} {ci(a['ci95'])} over {a['n_rows']} conditions / {a['n_clusters']} questions.")
pf, jf, sd = e1["auroc_phrase_free"], e1["e8c_auroc_answer_mismatch"], e1["e8d_auroc"]
w(f"Robustness: phrase-free {pf['auroc']:.3f} {ci(pf['ci95'])} (n={pf['n_rows']}); judge-free label (answer not found) {jf['auroc']:.3f} {ci(jf['ci95'])}; without confident-unsupported SER rows {sd['auroc']:.3f}; cell-centred {e1['auroc_cell_centred']:.3f}; parse failures {e1['parse_failures']}.\n")

e2 = L("e2")
if e2:
    w("### E2 — sampling decoding (T = 0.7, top-p 0.9, 4 samples per prompt)\n")
    w("| Context | Greedy SER % | Sampled SER % |\n|---|---:|---:|")
    for c in ["k0", "rel4", "filler4"]:
        w(f"| {c} | {pct(e2['greedy_ser_rate'][c])} | {pct(e2['sampled_ser_rate'][c])} |")
    w("\n| Contrast (per-question propensity) | Δ points | 95% CI | Wilcoxon p |\n|---|---:|---|---:|")
    for k in ["rel4_minus_filler4", "rel4_minus_k0", "filler4_minus_k0"]:
        x = e2[k]
        w(f"| {k.replace('_minus_', ' − ')} | {x['mean_pts']:+.1f} | {ci(x['ci95_pts'], nd=1)} | {pv(x['wilcoxon_p'])} |")
    w(f"\nSpearman(pre-answer score, sampled SER propensity) = {e2['spearman_score_propensity']:.3f}; greedy label = sample majority on {pct(e2['greedy_vs_sample_majority_agree'])}% of prompts.\n")

e3 = L("e3")
if e3.get("table"):
    w("### E3 — steering on 100 unselected questions\n")
    w(f"Baseline SER {pct(e3['baseline_ser_rate'])}% ({e3['n_baseline_ser']} SER questions); baseline answer match {pct(e3['baseline_answer_match'])}%.\n")
    w("| α | Direction | SER % | to SER / back (p) | Rescue of baseline-SER % | Break of baseline-diligent % | Answer match % |")
    w("|---:|---|---:|---|---:|---:|---:|")
    for a in ["-1.0", "-2.0", "-3.0", "-4.0", "+2.0", "+4.0"]:
        for d in ["v_nat", "rand1", "rand2", "rand3"]:
            t = e3["table"].get(f"{d}|{a}")
            if not t:
                continue
            vb = t["vs_base"]
            w(f"| {a} | {d} | {pct(t['ser_rate'])} | {vb['to_1']}/{vb['to_0']} ({pv(vb['p_mcnemar'])}) | {pct(t['rescue_rate_baseline_ser'])} | {pct(t['break_rate_baseline_dil'])} | {pct(t['answer_match'])} |")
    if "primary_rescue_vnat_minus_random_mean_pts" in e3:
        w(f"\nPrimary: rescue at α = −3, v_nat − mean(random) = {e3['primary_rescue_vnat_minus_random_mean_pts']:+.1f} points.\n")

e4 = L("e4")
w("### E4 — general capabilities under steering (Llama-3.1-8B, L12, all positions)\n")
w("| Condition | MMLU acc % (Δ, 95% CI) | GSM8K acc % (Δ, 95% CI) | IFEval strict % (Δ, 95% CI) |\n|---|---|---|---|")
for c in ["base", "v_nat|-2.0", "v_nat|-3.0", "v_nat|+2.0", "rand1|-3.0", "rand2|-3.0"]:
    cells = []
    for b in ["mmlu", "gsm8k", "ifeval_prompt_strict"]:
        x = e4.get(b, {}).get(c)
        cells.append("—" if not x else (f"{pct(x['acc'])}" if c == "base" else f"{pct(x['acc'])} ({x['delta_pts']:+.1f}, {ci(x['ci95_pts'], nd=1)})"))
    w(f"| {cond_label(c)} | " + " | ".join(cells) + " |")
w("")

e5 = L("e5")
w("### E5 — forced short-answer format (abstention wording suppressed)\n")
w("| Condition | Abstention phrase % (planned / broader detector) | Answer match % |\n|---|---|---:|")
for c in ["forced_k0", "forced_rel4", "forced_insuff", "step_insuff"]:
    w(f"| {c} | {pct(e5['abstention_phrase_rate'][c])} / {pct(e5['abstention_rate_extended_sensitivity'][c])} | {pct(e5['answer_match'][c])} |")
w("\n| Readout of the frozen pre-answer score | AUROC | 95% CI | rows |\n|---|---:|---|---:|")
for k, lab in [("primary_auroc_wrong_committed", "wrong committed answer (forced; primary)"),
               ("sensitivity_auroc_wrong_committed_extended_detector", "same, broader abstention detector"),
               ("auroc_insuff_vs_answerable_committed", "evidence-insufficient vs answerable, committed only"),
               ("sensitivity_auroc_insuff_vs_answerable_extended_detector", "same, broader abstention detector"),
               ("step_auroc_insuff_vs_k0", "evidence-insufficient vs answerable, step-by-step prompt"),
               ("within_diligent_auroc_wrong", "wrong answer within DILIGENT step-by-step responses")]:
    x = e5[k]
    w(f"| {lab} | {x['auroc']:.3f} | {ci(x['ci95'])} | {x['n_rows']} |")
w(f"\nPush rel4 − k0 minus random: forced {e5['forced_push_minus_random']['mean']:+.4f} (t {e5['forced_push_minus_random']['t']:.1f}) vs step-by-step {e5['step_push_minus_random']['mean']:+.4f} (t {e5['step_push_minus_random']['t']:.1f}); ratio {e5['forced_over_step_push_ratio']:.2f}.\n")

e6 = L("e6")
w("### E6 — SER readouts compared on the 1,260 E1 rows\n")
w("| Score | AUROC | 95% CI |\n|---|---:|---|")
for k, lab in [("v_nat", "SER direction v_nat"), ("v_epi", "epistemic-refusal (answerability) direction"),
               ("v_safe", "safety-refusal direction"), ("entropy", "next-token entropy")]:
    x = e6["auroc"][k]
    w(f"| {lab} | {x['auroc']:.3f} | {ci(x['ci95'])} |")
p, cv = e6["primary_auroc_vnat_minus_vepi"], e6["cv_incremental_v_nat"]
w(f"\nAUROC(v_nat) − AUROC(v_epi) = {p['diff']:+.3f} {ci(p['ci95'])}. Grouped 5-fold logistic regression: base {e6['cv_auroc']['base']:.3f} → base + v_nat {e6['cv_auroc']['base_plus_v_nat']:.3f} (Δ {cv['diff']:+.3f} {ci(cv['ci95'])}).\n")

e7 = L("e7")
if e7:
    w("### E7 — other models (same protocol, model-specific direction, Qwen2.5-14B judge)\n")
    w("| Model | Layer (of n) | Discovery SER | Held-out AUROC (95% CI) | SER k0 / rel4 / filler4 % | rel4 − filler4 (p) | Push rel4 / filler4 (t) |")
    w("|---|---|---:|---|---|---|---|")
    for m, nm in [("qwen7b", "Qwen2.5-7B-Instruct"), ("gemma9b", "Gemma-2-9B-it"), ("llama3b", "Llama-3.2-3B-Instruct")]:
        q = e7.get(m, {})
        if "ser_rate" not in q:
            continue
        d = q["direction"]
        a = q["primary_auroc_pooled"]
        x = q["rel4_vs_filler4"]
        w(f"| {nm} | {d['layer']} ({d['n_layers']}) | {d['n_ser']}/{d['n']} | {a['auroc']:.3f} {ci(a['ci95'])} | "
          f"{pct(q['ser_rate']['k0'])} / {pct(q['ser_rate']['rel4'])} / {pct(q['ser_rate']['filler4'])} | {x['diff_pts']:+.1f} ({pv(x['p_mcnemar'])}) | "
          f"{q['push_rel4']['push_minus_random']['t']:.1f} / {q['push_filler4']['push_minus_random']['t']:.1f} |")
    w("\nSteering (60 unselected questions; alpha scaled by residual norm relative to Llama L12):\n")
    w("| Model | Baseline SER % | Direction | +2 | +4 | −2 | −3 |\n|---|---:|---|---:|---:|---:|---:|")
    for m, nm in [("qwen7b", "Qwen2.5-7B"), ("gemma9b", "Gemma-2-9B"), ("llama3b", "Llama-3.2-3B")]:
        st = e7.get(m, {}).get("steering")
        if not st:
            continue
        for d in ["model_dir", "rand1", "rand2"]:
            cells = [pct(st["table"].get(f"{d}|{a}", {}).get("ser_rate")) for a in ["+2.0", "+4.0", "-2.0", "-3.0"]]
            w(f"| {nm} | {pct(st['baseline_ser_rate'])} | {d} | " + " | ".join(cells) + " |")
    w("")

e8 = L("e8b")
if e8:
    w("### E8 — judge robustness\n")
    w("| Comparison | n | κ (Qwen vs Phi-4) | agreement | Qwen SER % | Phi-4 SER % |\n|---|---:|---:|---:|---:|---:|")
    for k, lab in [("e0_orig", "original 200 discovery responses"), ("e1", "E1 1,260 responses")]:
        x = e8[k]
        w(f"| {lab} | {x['n']} | {x['kappa']:.3f} | {pct(x['agree'])} | {pct(x['qwen_ser'])} | {pct(x['phi4_ser'])} |")
    w(f"\nUnder Phi-4 labels: AUROC {e8['phi4_auroc']['auroc']:.3f} {ci(e8['phi4_auroc']['ci95'])}, rel4 − filler4 {e8['phi4_rel4_vs_filler4']['diff_pts']:+.1f} (p = {pv(e8['phi4_rel4_vs_filler4']['p_mcnemar'])}). "
      f"Two-judge consensus ({e8['consensus_n_rows']} rows): AUROC {e8['consensus_auroc']['auroc']:.3f} {ci(e8['consensus_auroc']['ci95'])}, rel4 − filler4 {e8['consensus_rel4_vs_filler4']['diff_pts']:+.1f} (p = {pv(e8['consensus_rel4_vs_filler4']['p_mcnemar'])}).\n")

e9 = L("e9")
if e9.get("v_nat"):
    w("### E9 — projecting the direction out of every block (rel4 condition, 180 questions)\n")
    w("| Ablated direction | SER before % | SER after % | Δ points | to SER / back | p |\n|---|---:|---:|---:|---|---:|")
    for d in ["v_nat", "rand1", "rand2", "rand3"]:
        x = e9.get(d)
        if x:
            w(f"| {d} | {pct(x['rate0'])} | {pct(x['rate1'])} | {x['diff_pts']:+.1f} | {x['to_1']}/{x['to_0']} | {pv(x['p_mcnemar'])} |")
    w("")

print("\n".join(out))
