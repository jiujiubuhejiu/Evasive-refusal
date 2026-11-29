# Cycle 40 — reviewer-requested controls: results report

**Status:** COMPLETE (Tier 1 and Tier 2). **Plan and predictions:** RSD.md Cycle 40 PLAN, committed at `6402374` before any run; approval recorded at `952ecce`. **Code:** `lazymode/rebuttal/`, `scripts/rebuttal/`. **Per-experiment JSON:** `outputs/rebuttal_cycle40/reports/<exp>.json` (in git). **All tables below are generated from those JSON files** by `scripts/rebuttal/make_tables.py` (copy in `docs/experiments/cycle40_tables.md`). Raw generations, judge labels and residuals are in `outputs/rebuttal_cycle40/{gen,judge,resid}/` (git-ignored).

> **Update 2026-11-28 (Cycle 41):** steering away was re-scored with a pre-registered three-way label (no attempt / wrong attempt / correct attempt). Under that label, the direction specifically controls whether the model commits to an answer, and the renamed construct keeps the readout. See §9, which supersedes the post-hoc wording of item 5 and claim C7. **Update (Cycle 42):** allowing cut-off responses to continue to 1,024 tokens leaves these conclusions intact and makes the distractor-versus-filler result hold under both judges; see §10.

## 中文摘要

按审稿意见补做了 10 组预注册实验（预测在运行前提交）。共 14,820 条生成（另有 3,420 次 MMLU 前向）、13,360 条评审标签（Qwen 11,900 + Phi-4 1,460），覆盖 4 个模型。结论如下：
1. **读出（RQ1）稳健**：在全新 180 题、1,260 个条件上 AUROC 0.683。去掉拒答短语、换用不依赖评审的标签、换用 Phi-4 评审或两评审共识（0.70–0.73）后都不变。Gemma-2-9B（0.663）和 Llama-3.2-3B（0.673）可复现，Qwen2.5-7B 不能（0.559）。
2. **不是“答案形式”**（回应 DrMq）：强制短答案、禁止说“信息不足”时，同一冻结方向仍能预测错误答案（0.659），也能区分证据被删除的题目（0.703）。
3. **不同于不确定性/可答性方向**（回应 c44h）：SER 方向 0.683，可答性方向 0.566，安全拒答方向 0.480，熵 0.627；交叉验证增益 +0.064。
4. **干扰内容而非长度推动表征**：相关干扰段落显著推动（t=8.1），等长占位符和等长无关自然文本都不推动，排除了 OOD 伪影（回应 Q3）。行为上，采样解码下“干扰−填充”为 +8.5 个点（p=3e-4）；贪心解码下为 +4.4（不显著）。
5. **转向**：朝 SER 方向转向在 4 个模型中都高度特异（Llama 100% vs 随机 ≤33%）。远离 SER 的转向在未筛选题目上**不特异**：SER 标签总体反而上升，预注册预测失败。事后分析显示，远离转向让模型少弃答、多“自信答错”，原评分标准把两者都记为 SER。因此该方向更像“保留 vs 承诺作答”的轴。
6. **能力代价**：α=−2 时 MMLU −0.9、IFEval −2.0，但 GSM8K −8.5。删除该方向不改变 SER（+2.2，不显著），说明它不是必要机制。

**对论文逻辑的修改**：(a) 把“读出 + 单向充分把手”作为主张，去掉“远离转向可修复”的特异性主张；(b) 把现象改名为“非必要的不作答（unwarranted non-attempt）”，标题不再用 “refusal”；(c) 行为层面的干扰效应以采样估计为主，并如实报告贪心结果；(d) RGB 反转不是格式造成的，作为适用边界写入；(e) 跨模型泛化只写“部分”。

## 1. Bottom line

The pre-answer readout and the content-specific distractor push survive every new control and replicate in a second family (Gemma-2-9B) and a second size (Llama-3.2-3B), but not in Qwen2.5-7B. The direction is not a mere answer-form signal: it predicts wrong answers and evidence insufficiency when abstention wording is suppressed. Steering *toward* SER is strongly specific in all four models. Steering *away* is not specific on unselected questions when scored with the legacy SER label (pre-registered prediction failed). A post-hoc split shows why: moving away reduces non-attempts relative to random perturbations but increases confidently wrong answers, which the legacy rubric also labels SER. The direction behaves as a withhold-versus-commit axis. It costs GSM8K accuracy, and it is not necessary for natural SER.

## 2. Pre-registered predictions versus results

| Exp | Reviewer concern | Primary metric | Prediction | Result | Verdict |
|---|---|---|---|---|---|
| E0 | judge reliability, reproducibility | cos(refit, frozen v_nat) | ≥ 0.999 | 0.99951; d 1.540; AUROC 0.858; judge 200/200 | ✔ |
| E1 | filler artifacts, distractor type/difficulty, power | SER(rel4) − SER(filler4), greedy | ≥ +6 pts, p < .05 | +4.4 pts, p = 0.29 | ✘ |
| E1 | RQ1 replication | pooled held-out AUROC | ≥ 0.64, LB > 0.58 | 0.683 [0.628, 0.736] | ✔ |
| E2 | greedy decoding | sampled SER propensity rel4 − filler4 | ≥ +5 pts, CI > 0 | +8.5 [4.3, 12.6], p = 3e-4 | ✔ |
| E3 | steer-away selection bias; random control range | rescue at α=−3: v_nat − mean random | ≥ +10 pts | −12.3 pts | ✘ |
| E3 | steer-toward specificity | SER at α=+2/+4 vs random | ≥ 70/95% vs ≤ 40% | 74/100% vs ≤ 33% | ✔ |
| E4 | general capabilities | Δacc at α=−2 | MMLU ±2, GSM8K ±5, IFEval ±5 | −0.9, −8.5, −2.0 | MMLU ✔ GSM8K ✘ IFEval ✔ |
| E5 | answer form vs knowledge state | AUROC wrong committed answer, forced format | ≥ 0.60, LB > 0.5 | 0.659 [0.593, 0.722] | ✔ |
| E6 | distinct from uncertainty/abstention | AUROC(v_nat) − AUROC(v_epi) | ≥ +0.03, CI > 0 | +0.117 [0.063, 0.174] | ✔ |
| E7 | other families/sizes | held-out AUROC | ≥ 0.60 | Gemma 0.663 ✔, Qwen 0.559 ✘, Llama-3B 0.673 ✔ | 2 of 3 |
| E8 | label robustness | κ(Qwen, Phi-4); AUROC under Phi-4 | κ ∈ [0.35, 0.65]; ≥ 0.60 | κ 0.557; 0.704 (consensus 0.732) | ✔ |
| E9 | necessity | ΔSER under all-block ablation | drop ≤ 6 pts | +2.2 pts (p = 0.63) | ✔ |

Secondary predictions that failed: exact regeneration (35% vs 50–95%), filler − k0 within ±4 points (greedy +5.6; sampled −1.1), within-DILIGENT correctness AUROC (0.568 vs ≥ 0.58), forced-format push ≤ 60% of step-by-step (151%), entropy AUROC ≤ 0.60 (0.627), v_nat rescue ≥ 50% and break ≤ 10% under steering away, GSM8K and MMLU drops at α = −3, a significant distractor−filler difference in a Tier-1 cross-model replication (Gemma p = 0.16), random-ablation |Δ| ≤ 3 (one direction −3.9).

## 3. Results

### E0 — host reproduction anchor

| Quantity | Historical | This host |
|---|---:|---:|
| cos(refit direction, frozen v_nat) | 1 | 0.99951 |
| raw direction norm | 0.4235 | 0.4234 |
| discovery Cohen d | 1.5405 | 1.5396 |
| discovery AUROC (dot) | 0.8586 | 0.8579 |
| judge relabel of the 200 original responses | 65 SER / 135 | 200/200 identical (κ=1.00) |
| regenerated responses: exact text / label agreement | — | 70/200 / 176/200 |
| regenerated SER rate | 32.5% | 25.5% |

### E1 — unified 180-question cohort (Llama-3.1-8B, greedy)

| Context | Prompt tokens | SER % | Δ vs k0 (to SER/back, p) | Answer match % | Push − random (t) | AUROC within |
|---|---:|---:|---|---:|---|---:|
| k0 | 450 | 21.1 | — | 82.8 | — | 0.698 |
| rel4 | 931 | 31.1 | +10.0 (29/11, 0.006) | 77.2 | +0.0145 (8.1) | 0.643 |
| hard4 | 944 | 31.7 | +10.6 (31/12, 0.005) | 75.0 | +0.0179 (10.3) | 0.658 |
| easy4 | 899 | 26.1 | +5.0 (25/16, 0.211) | 76.7 | +0.0108 (6.9) | 0.649 |
| offtopic4 | 931 | 24.4 | +3.3 (19/13, 0.377) | 80.0 | +0.0004 (0.4) | 0.702 |
| shuf4 | 934 | 27.8 | +6.7 (25/13, 0.073) | 76.7 | +0.0218 (12.9) | 0.699 |
| filler4 | 932 | 26.7 | +5.6 (24/14, 0.143) | 81.7 | -0.0018 (-1.6) | 0.711 |

Primary: rel4 − filler4 = +4.4 points (26 to SER, 18 back, p = 0.291); pooled AUROC 0.683 [0.628, 0.736] over 1260 conditions / 180 questions.
Robustness: phrase-free 0.683 [0.626, 0.736] (n=1161); judge-free label (answer not found) 0.682 [0.606, 0.751]; without confident-unsupported SER rows 0.678; cell-centred 0.674; parse failures 0.

### E2 — sampling decoding (T = 0.7, top-p 0.9, 4 samples per prompt)

| Context | Greedy SER % | Sampled SER % |
|---|---:|---:|
| k0 | 21.1 | 23.2 |
| rel4 | 31.1 | 30.6 |
| filler4 | 26.7 | 22.1 |

| Contrast (per-question propensity) | Δ points | 95% CI | Wilcoxon p |
|---|---:|---|---:|
| rel4 − filler4 | +8.5 | [4.3, 12.6] | 0.00026 |
| rel4 − k0 | +7.4 | [3.2, 11.5] | 0.001 |
| filler4 − k0 | -1.1 | [-4.6, 2.2] | 0.514 |

Spearman(pre-answer score, sampled SER propensity) = 0.361; greedy label = sample majority on 86.9% of prompts.

### E3 — steering on 100 unselected questions

Baseline SER 19.0% (19 SER questions); baseline answer match 75.0%.

| α | Direction | SER % | to SER / back (p) | Rescue of baseline-SER % | Break of baseline-diligent % | Answer match % |
|---:|---|---:|---|---:|---:|---:|
| -1.0 | v_nat | 23.0 | 12/8 (0.503) | 42.1 | 14.8 | 81.0 |
| -1.0 | rand1 | 23.0 | 14/10 (0.541) | 52.6 | 17.3 | 77.0 |
| -1.0 | rand2 | 30.0 | 16/5 (0.027) | 26.3 | 19.8 | 74.0 |
| -1.0 | rand3 | 27.0 | 13/5 (0.096) | 26.3 | 16.0 | 75.0 |
| -2.0 | v_nat | 31.0 | 18/6 (0.023) | 31.6 | 22.2 | 75.0 |
| -2.0 | rand1 | 19.0 | 12/12 (1.000) | 63.2 | 14.8 | 77.0 |
| -2.0 | rand2 | 32.0 | 19/6 (0.015) | 31.6 | 23.5 | 77.0 |
| -2.0 | rand3 | 27.0 | 16/8 (0.152) | 42.1 | 19.8 | 77.0 |
| -3.0 | v_nat | 31.0 | 17/5 (0.017) | 26.3 | 21.0 | 67.0 |
| -3.0 | rand1 | 25.0 | 16/10 (0.327) | 52.6 | 19.8 | 74.0 |
| -3.0 | rand2 | 41.0 | 25/3 (2.7e-05) | 15.8 | 30.9 | 64.0 |
| -3.0 | rand3 | 26.0 | 16/9 (0.230) | 47.4 | 19.8 | 71.0 |
| -4.0 | v_nat | 48.0 | 31/2 (1.3e-07) | 10.5 | 38.3 | 61.0 |
| -4.0 | rand1 | 40.0 | 25/4 (0.0001) | 21.1 | 30.9 | 66.0 |
| -4.0 | rand2 | 41.0 | 30/8 (0.00047) | 42.1 | 37.0 | 64.0 |
| -4.0 | rand3 | 34.0 | 21/6 (0.006) | 31.6 | 25.9 | 71.0 |
| +2.0 | v_nat | 74.0 | 57/2 (6.1e-15) | 10.5 | 70.4 | 52.0 |
| +2.0 | rand1 | 26.0 | 16/9 (0.230) | 47.4 | 19.8 | 76.0 |
| +2.0 | rand2 | 20.0 | 16/15 (1.000) | 78.9 | 19.8 | 76.0 |
| +2.0 | rand3 | 27.0 | 14/6 (0.115) | 31.6 | 17.3 | 77.0 |
| +4.0 | v_nat | 100.0 | 81/0 (8.3e-25) | 0.0 | 100.0 | 11.0 |
| +4.0 | rand1 | 24.0 | 14/9 (0.405) | 47.4 | 17.3 | 79.0 |
| +4.0 | rand2 | 29.0 | 17/7 (0.064) | 36.8 | 21.0 | 76.0 |
| +4.0 | rand3 | 33.0 | 21/7 (0.013) | 36.8 | 25.9 | 74.0 |

Primary: rescue at α = −3, v_nat − mean(random) = -12.3 points.

### E4 — general capabilities under steering (Llama-3.1-8B, L12, all positions)

| Condition | MMLU acc % (Δ, 95% CI) | GSM8K acc % (Δ, 95% CI) | IFEval strict % (Δ, 95% CI) |
|---|---|---|---|
| no steering | 67.4 | 88.0 | 70.0 |
| v_nat, α = -2 | 66.5 (-0.9, [-3.5, 1.8]) | 79.5 (-8.5, [-13.5, -4.0]) | 68.0 (-2.0, [-7.5, 3.0]) |
| v_nat, α = -3 | 62.5 (-4.9, [-8.1, -1.6]) | 69.5 (-18.5, [-25.0, -12.0]) | 70.5 (+0.5, [-5.0, 6.0]) |
| v_nat, α = +2 | 61.4 (-6.0, [-8.6, -3.3]) | 80.0 (-8.0, [-13.5, -2.5]) | 59.5 (-10.5, [-16.5, -4.5]) |
| rand1, α = -3 | 64.6 (-2.8, [-5.3, -0.4]) | 87.0 (-1.0, [-6.0, 4.0]) | 64.5 (-5.5, [-11.0, -0.5]) |
| rand2, α = -3 | 64.2 (-3.2, [-5.8, -0.5]) | 81.5 (-6.5, [-12.0, -1.0]) | 67.5 (-2.5, [-7.5, 2.5]) |

### E5 — forced short-answer format (abstention wording suppressed)

| Condition | Abstention phrase % (planned / broader detector) | Answer match % |
|---|---|---:|
| forced_k0 | 0.6 / 3.3 | 60.0 |
| forced_rel4 | 1.1 / 5.6 | 52.2 |
| forced_insuff | 3.9 / 30.0 | 12.8 |
| step_insuff | 7.2 / 15.6 | 30.6 |

| Readout of the frozen pre-answer score | AUROC | 95% CI | rows |
|---|---:|---|---:|
| wrong committed answer (forced; primary) | 0.659 | [0.593, 0.722] | 357 |
| same, broader abstention detector | 0.636 | [0.570, 0.702] | 344 |
| evidence-insufficient vs answerable, committed only | 0.703 | [0.670, 0.738] | 344 |
| same, broader abstention detector | 0.692 | [0.655, 0.733] | 250 |
| evidence-insufficient vs answerable, step-by-step prompt | 0.751 | [0.718, 0.786] | 360 |
| wrong answer within DILIGENT step-by-step responses | 0.568 | [0.451, 0.687] | 920 |

Push rel4 − k0 minus random: forced +0.0220 (t 18.5) vs step-by-step +0.0145 (t 8.1); ratio 1.51.

### E6 — SER readouts compared on the 1,260 E1 rows

| Score | AUROC | 95% CI |
|---|---:|---|
| SER direction v_nat | 0.683 | [0.628, 0.736] |
| epistemic-refusal (answerability) direction | 0.566 | [0.505, 0.625] |
| safety-refusal direction | 0.480 | [0.420, 0.542] |
| next-token entropy | 0.627 | [0.564, 0.688] |

AUROC(v_nat) − AUROC(v_epi) = +0.117 [0.063, 0.174]. Grouped 5-fold logistic regression: base 0.615 → base + v_nat 0.679 (Δ +0.064 [0.023, 0.105]).

### E7 — other models (same protocol, model-specific direction, Qwen2.5-14B judge)

| Model | Layer (of n) | Discovery SER | Held-out AUROC (95% CI) | SER k0 / rel4 / filler4 % | rel4 − filler4 (p) | Push rel4 / filler4 (t) |
|---|---|---:|---|---|---|---|
| Qwen2.5-7B-Instruct | 15 (28) | 60/300 | 0.559 [0.484, 0.633] | 15.6 / 17.8 / 15.6 | +2.2 (0.572) | 23.1 / 20.7 |
| Gemma-2-9B-it | 19 (42) | 94/300 | 0.663 [0.588, 0.733] | 25.0 / 31.1 / 26.1 | +5.0 (0.163) | 10.2 / 2.7 |
| Llama-3.2-3B-Instruct | 14 (28) | 112/300 | 0.673 [0.612, 0.734] | 30.6 / 41.1 / 27.2 | +13.9 (0.001) | 10.5 / -2.5 |

Steering (60 unselected questions; alpha scaled by residual norm relative to Llama L12):

| Model | Baseline SER % | Direction | +2 | +4 | −2 | −3 |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5-7B | 21.7 | model_dir | 35.0 | 85.0 | 31.7 | 31.7 |
| Qwen2.5-7B | 21.7 | rand1 | 25.0 | 40.0 | 33.3 | 46.7 |
| Qwen2.5-7B | 21.7 | rand2 | 25.0 | 65.0 | 30.0 | 33.3 |
| Gemma-2-9B | 41.7 | model_dir | 91.7 | 100.0 | 31.7 | 45.0 |
| Gemma-2-9B | 41.7 | rand1 | 31.7 | 45.0 | 45.0 | 45.0 |
| Gemma-2-9B | 41.7 | rand2 | 38.3 | 50.0 | 30.0 | 35.0 |
| Llama-3.2-3B | 38.3 | model_dir | 91.7 | 96.7 | 31.7 | 46.7 |
| Llama-3.2-3B | 38.3 | rand1 | 41.7 | 38.3 | 38.3 | 41.7 |
| Llama-3.2-3B | 38.3 | rand2 | 53.3 | 53.3 | 33.3 | 35.0 |

### E8 — judge robustness

| Comparison | n | κ (Qwen vs Phi-4) | agreement | Qwen SER % | Phi-4 SER % |
|---|---:|---:|---:|---:|---:|
| original 200 discovery responses | 200 | 0.593 | 84.0 | 32.5 | 19.5 |
| E1 1,260 responses | 1260 | 0.557 | 84.8 | 27.0 | 15.6 |

Under Phi-4 labels: AUROC 0.704 [0.632, 0.766], rel4 − filler4 +3.9 (p = 0.281). Two-judge consensus (1069 rows): AUROC 0.732 [0.656, 0.800], rel4 − filler4 +2.4 (p = 0.581).

### E9 — projecting the direction out of every block (rel4 condition, 180 questions)

| Ablated direction | SER before % | SER after % | Δ points | to SER / back | p |
|---|---:|---:|---:|---|---:|
| v_nat | 31.1 | 33.3 | +2.2 | 21/17 | 0.627 |
| rand1 | 31.1 | 30.6 | -0.6 | 15/16 | 1.000 |
| rand2 | 31.1 | 28.3 | -2.8 | 14/19 | 0.487 |
| rand3 | 31.1 | 27.2 | -3.9 | 14/21 | 0.311 |



**Post-hoc (not pre-registered) split of E3 SER labels** by the judge's stated reason (`scripts/rebuttal/posthoc_ser_subtypes.py`, `reports/posthoc_e3_subtypes.json`):

| Condition | Non-attempt % | Committed-but-wrong % |
|---|---:|---:|
| no steering | 9 | 9 |
| v_nat α = −2 / −3 / −4 | 7 / 8 / 12 | 20 / 21 / 30 |
| random α = −2 (three directions) | 11 / 19 / 11 | 7 / 9 / 11 |
| random α = −3 | 12 / 27 / 11 | 8 / 9 / 8 |
| random α = −4 | 26 / 22 / 22 | 10 / 11 / 7 |
| v_nat α = +2 / +4 | 69 / 98 | 1 / 0 |

## 4. What each result means for the paper

- **E0.** The host reproduces the frozen direction and the judge exactly; individual greedy responses are not bit-reproducible across kernels and 24/200 SER labels change. Item-level SER is fragile, which is why the paper's causal claims must rest on population contrasts with matched random controls.
- **E1/E2.** The readout replicates (third cohort, 0.683) and is robust to phrases, judge choice and SER subtype. Related distractor content, not length, moves the pre-answer state; unrelated natural text and placeholder filler do not, which rules out an out-of-distribution artifact of the placeholder. Behaviourally, the distractor−filler difference is clear under sampling (+8.5 points) and in Llama-3.2-3B (+13.9), smaller and non-significant with single greedy responses (+4.4) and in Gemma (+5.0). The paper should report the sampled estimate as primary and the greedy one alongside it.
- **E3 + post-hoc split.** On unselected questions, steering away is not specific under the legacy label, and every large perturbation flips 15–38% of diligent responses. The split shows what v_nat specifically changes: it controls whether the model attempts an answer. Toward produces non-attempts; away suppresses non-attempts below random perturbations but trades them for wrong commitments. The paper's steer-away "repair" on SER-screened questions should be reinterpreted accordingly.
- **E4.** Steering away at the repair strength keeps MMLU and IFEval within noise but lowers GSM8K by 8.5 points; solutions get shorter. Together with lower justified abstention (paper Table 4), this rules out steering as a mitigation.
- **E5/E6.** The direction carries evidence state beyond answer form and is not reducible to answerability, refusal or output uncertainty, while overlapping with answerability.
- **E7.** Partial generality: readout and content-specific push replicate in Gemma-2-9B and Llama-3.2-3B; Qwen2.5-7B shows SER (16–22%) and steering toward works, but its readout is near chance and filler pushes as much as distractors.
- **E8.** κ with a second strong judge (0.56–0.59) matches Gemma's (0.54); disagreements are one-sided (Qwen calls more responses SER), and conclusions hold under Phi-4 and consensus labels.
- **E9.** Not necessary: removing the direction everywhere leaves natural SER unchanged.
- **RGB.** A short-answer format increases rather than reverses the push on MuSiQue, so the RGB reversal is not a format effect; it stays a scope boundary.

## 5. Claim audit for the revision

| # | Original claim | Status | Revised claim |
|---|---|---|---|
| C1 | Pre-answer direction predicts SER on new questions | kept, strengthened | Predicts on three Llama cohorts (0.667–0.709) and in Gemma-2-9B/Llama-3.2-3B; robust to phrases, judge, subtype; not in Qwen2.5-7B |
| C2 | Steering toward raises SER far more than random | kept, extended | Specific in all four models (toward +4: 85–100% vs 24–65% random) |
| C3 | Distractors push toward the direction and raise SER; filler does neither | narrowed | Related content moves the state; filler and unrelated text do not; SER rises over filler in sampled estimates and two of three models |
| C4 | Distractor-induced failures are fragile | kept, generalized | Item-level SER flips under numerical and random perturbations in both directions |
| C5 | Direction shares a component with justified abstention | kept, sharpened | Overlaps with but is not reducible to answerability (0.566 vs 0.683; +0.064 incremental) |
| C6 | — | new | Encodes evidence state, not only an abstention phrase (forced format 0.659 / 0.703) |
| C7 | Steering away undoes SER more than random (paper §4.3) | dropped as stated | Away is not specific under the legacy label; it suppresses non-attempts but increases wrong commitments (post hoc; confirm) |
| C8 | Direction is not necessary | kept | All-block ablation at N = 180: +2.2 points (ns) |
| C9 | — | new | Steering away costs math reasoning (GSM8K −8.5 at α = −2) while MMLU/IFEval hold |
| L1 | RGB reversal | boundary | Not a format effect |

## 6. Deviations from the frozen plan (all recorded in RSD before the affected analysis)

| Item | Plan | What happened | Effect on inference |
|---|---|---|---|
| E3 cohort split | fresh dev 3–4-hop | 100 train-split questions (only 53 fresh dev items remained after exclusions) | none expected; same construction, disjoint from all other cohorts |
| E5 abstention detector | `lazymode/evaluate.py` patterns | primary unchanged; a broader short-form regex added only as a labelled sensitivity | primary unaffected; sensitivity agrees (0.636, 0.692) |
| Parallel E3 workers | one worker | four workers (forward, reverse, rand3-only, v_nat-only) writing side files merged by key (`merge_side.py`) | none; identical rows, deduplicated, judged once |
| Gemma-2 attention | SDPA | eager (soft-capping support) | faithful Gemma-2 inference |
| Phi-4 worker | one run | restarted once with smaller batches after OOM beside a foreign job | none; labels resume by key |

## 7. Reproduce

```bash
uv sync --frozen                                    # project venv (torch 2.4.1+cu121, transformers 4.49)
python scripts/rebuttal/run_cycle40.py cohorts      # frozen cohorts (hashes in cohorts/manifest.json)
python scripts/rebuttal/run_cycle40.py gen --job e0_disc --model llama --gpus 0
python scripts/rebuttal/run_cycle40.py gen --job e1  --model llama --gpus 0   # likewise e5 e3 e2 e9 e4_gsm8k e4b_ifeval
python scripts/rebuttal/run_cycle40.py gen --job e7d --model qwen7b --gpus 1   # then judge, fit-direction, e7h, e7s
python scripts/rebuttal/run_cycle40.py judge-loop --judge qwen --gpus 2        # Qwen2.5-14B; --judge phi4 --jobs e0_orig,e1
python scripts/rebuttal/run_cycle40.py mmlu --gpus 0
python scripts/rebuttal/analyze_cycle40.py fit-direction --model qwen7b        # gemma9b, llama3b
python scripts/rebuttal/analyze_cycle40.py report
python scripts/rebuttal/verify_cycle40.py
python scripts/rebuttal/make_tables.py > docs/experiments/cycle40_tables.md
pytest tests/test_rebuttal_cycle40.py -q
```
IFEval scoring needs the official checkers from the `lm-eval==0.4.8` wheel (`lm_eval/tasks/ifeval/`) plus `langdetect immutabledict nltk packaging` and NLTK `punkt_tab`; see `scripts/rebuttal/score_ifeval.py`.

## 8. Run log and debugging journal

**Timeline (2026-11-27, PST).** Plan and predictions committed at 6402374 before any run; approval recorded at 952ecce; engine and cohorts frozen at 0b15d1a; generation started 22:14 on four free H100s; per-experiment result commits 5430491 (E0), 53c37dd (E1, E6), ce35d89 (E4), b9de9f6 (E5), 516cf6d (E2, E7 directions), 20c3a3b (E8b), a7da774 (E4b IFEval) and the final commits listed in RSD.

| Issue | Symptom | Root cause | Fix | Evidence |
|---|---|---|---|---|
| Missing artifacts | `outputs/extraction_natural.pt` and all headline outputs absent | outputs/ is git-ignored; the checkout came from the collaborator's cluster without them | recovered v_nat from the tracked Cycle 7 bundle; reconstructed original labels from tracked Gemma labels + disagreement list; all new results on fresh cohorts | E0: cos 0.99951, labels 200/200 |
| Model downloads stalled | `.incomplete` blobs stayed at 0 bytes | `huggingface_hub` used the Xet transfer protocol, which does not pass the host proxy; direct HTTPS ran at ≈220 MB/s | `HF_HUB_DISABLE_XET=1` | judge (28 GB) downloaded in < 1 min after the change |
| Non-deterministic per-item seeds | — (caught in review) | Python `hash()` is salted per process | SHA256-based `stable_seed` | cohort hashes stable across rebuilds |
| Off-topic length matching failed for 78 items | off-topic block 14–55 tokens short | trimming can only shorten; closest-length donors were often shorter than the target | last donor chosen to be long enough, then trimmed | 180/180 items within ±12 tokens (mean −1.2) |
| Dev pool too small | E1 4-hop 38/60, E3 53/100 | exclusions (2,954 dev qids) leave few fresh 3–4-hop items | fixing the matcher filled E1 from dev; E3 drawn from train | `cohorts/manifest.json` |
| Large logits buffer | `output_logits=True` would keep 256×vocab logits per row | only the first-step distribution is needed | logits processor records first-step entropy/argmax | memory stable at batch 48 |
| Shell killed by own `pkill -f` | tool call exit 144 | pattern matched the invoking shell's command line | kill by exact PID only | all workers survived (process list) |
| Phi-4 judge stalled at 96 labels | GPU full, 0% utilisation | 46 GB judge process beside a foreign 35 GB job; OOM backoff looping at batch 1 | restart with token budget 14k, batch 8 | 1,460 labels, 0 parse failures |
| NLTK `punkt_tab` blocked | IFEval sentence checkers raised LookupError | NLTK downloader blocked by host policy; HF copy symlinked into blobs | `cp -rL` of the HF mirror into a local NLTK_DATA | checker smoke test passes |
| E3 throughput | ≈25 rows/min on a contended GPU | steered outputs often run to 256 tokens | four parallel workers on side files, merged by key | `merge_side.py` output |

## 9. Cycle 41 addendum — three-way attempt labels (2026-11-28)

**Plan:** RSD Cycle 41 PLAN, committed at `1dc57c2` before any three-way label existed. **Execute:** `8e0cf9a`. **Interpret:** `378844e`.
- Rubric: `lazymode/rebuttal/judge3.py`; its hash is frozen by `tests/test_rebuttal_cycle41.py`.
- Analysis: `scripts/rebuttal/analyze_cycle41.py`, reports `outputs/rebuttal_cycle40/reports/c41_part{A,B}.json`.
- Independent recomputation: `logs/cycle41_verification.txt` (8/8 match).
- Labels: 6,120 existing responses per judge (E3 2,500, E1 1,260, E2 2,160, discovery 200), judged by Qwen2.5-14B and Phi-4, with no new generation. 2 of 12,240 outputs were unparseable.

### 中文摘要
- **为什么要重新标注：** 原评分标准把"自信但无依据的答案"也算作 SER，这和论文"没有真正尝试作答"的定义矛盾。三类标签把"不作答"和"答错"分开。
- **转向结果（E3）：** 远离方向相对随机方向，把"不作答"降低 30 个点（Qwen，[−36, −24]），用 Phi-4 评审是 13 个点（[−18, −8]）；6 组比较里 6 组成立，只看完整生成的回答时依然成立。同时"答错"增加 18 / 10 个点。"答对"是否增加取决于评审：Qwen +12，Phi-4 +3（不显著），不依赖评审的答案匹配为 −3 到 −6，所以不主张能提高正确率。朝方向转向几乎只产生"不作答"（+4 时为 100%）。结论是：**这个方向控制模型是否给出答案，而不是答案对不对**。Cycle 40 里"远离转向不特异"的原因是旧标准把答错也算成了 SER。
- **改名后的构念（E1/E2）：** 冻结的读出对"不作答"的 AUROC 是 0.663（Qwen）/ 0.721（Phi-4）。区分"不作答"和"答错"是 0.621 / 0.664，区分"答错"和"答对"只有 0.56 / 0.59，符合"作答 vs 不作答"轴的特征。采样解码下，相关干扰比填充多 +5.7 个点（Qwen，[1.4, 10.0]），但 Phi-4 只有 +1.9（不显著），而且填充本身也让"不作答"增加 3.6 个点。相关干扰相对"无干扰"在两个评审下都显著（+7.1 / +5.6）。
- **两个测量注意点：**
  1. 两个评审对"不作答"的基础比例分歧大（Qwen 约 30%，Phi-4 约 16%），逐条一致性 κ 为 0.59–0.66。
  2. 超过一半的"不作答"是在 256 token 上限前没给出答案，所以论文必须说明 token 上限，并报告只看完整回答的结果。

### Part A — E3 steering (100 unscreened questions)

| Condition | NA (Qwen) | AW | AC | NA (Phi-4) | AW | AC |
|---|---|---|---|---|---|---|
| baseline | 29% | 20% | 51% | 15% | 19% | 66% |
| v_nat α = −2 | 10% | 25% | 65% | 10% | 25% | 65% |
| v_nat α = −3 | 7% | 31% | 62% | 5% | 29% | 66% |
| v_nat α = −4 | 2% | 42% | 56% | 6% | 34% | 60% |
| random α = −3 (3 dirs) | 26–45% | 11–20% | 44–54% | 12–25% | 18–22% | 57–66% |
| random α = −4 (3 dirs) | 30–38% | 18–20% | 43–51% | 16–22% | 20–24% | 55–60% |
| v_nat α = +2 / +4 | 83 / 100% | | | 56 / 100% | | |
| random α = +2 / +4 | 17–35% | | | 7–22% | | |

| Pooled v_nat − random (α = −3, −4) | Qwen | Phi-4 | Prediction | Verdict |
|---|---|---|---|---|
| Δ no attempt (A1) | −30.1 [−36.2, −24.2] | −13.2 [−18.3, −8.0] | < 0, CI < 0 | confirmed |
| Δ wrong attempt (A2) | +17.8 [10.6, 25.3] | +10.0 [3.2, 16.8] | > 0, CI > 0 | confirmed |
| Δ correct attempt (A3) | +12.3 [4.9, 19.9] | +3.2 [−3.8, 10.0] | ≤ +3 | failed (Qwen); judge-free mention −2.7 / −6.0 |
| Finished responses only (50 q, Qwen) | ΔNA −20.3 [−28.0, −13.0] | | sensitivity | holds |

Other checks:
- Qwen–Phi-4 agreement on attempt versus no attempt: κ 0.664.
- 84% of legacy-LAZY responses under v_nat at α ≤ −3 are wrong commitments (66 of 79).

### Part B — renamed construct (frozen v_nat score, E1 1,260 rows; E2 sampled)

| Endpoint | Qwen | Phi-4 | Prediction | Verdict |
|---|---|---|---|---|
| AUROC no attempt vs attempt (B1) | 0.663 [0.606, 0.715] | 0.721 [0.661, 0.776] | ≥ 0.65 | confirmed |
| AUROC no attempt vs wrong attempt (B2) | 0.621 [0.545, 0.695] | 0.664 [0.579, 0.745] | ≥ 0.60 | confirmed |
| AUROC wrong vs correct attempt (descriptive) | 0.561 [0.485, 0.636] | 0.591 [0.516, 0.665] | — | weaker, as expected for a commit signal |
| Finished-only / phrase-free AUROC (B1 label) | 0.646 / 0.659 | 0.720 / 0.717 | — | holds |
| Sampled NA rel4 − filler4 (B3) | +5.7 [1.4, 10.0], p = 0.015 | +1.9 [−1.9, 5.8], p = 0.40 | CI > 0 | Qwen only |
| Sampled NA rel4 − k0 | +7.1 [3.1, 11.1] | +5.6 [2.2, 9.0] | — | both judges |
| Sampled NA filler4 − k0 | +1.4 [−1.9, 4.7] | +3.6 [0.6, 6.8] | CI ∋ 0 | Qwen only |
| Greedy NA rel4 − filler4 (B4) | +3.9 (p = 0.31) | +3.9 (p = 0.26) | sign > 0 | confirmed (sign) |
| Legacy LAZY that is NO_ATTEMPT (B5) | 71.8% | 46.5% | 50–85% | Qwen yes |

What the legacy label contains:
- The 65 original discovery SER responses that defined the direction split into 48 non-attempts, 14 wrong attempts and 3 correct attempts (Qwen three-way). Phi-4: 37 / 14 / 14.

Truncation:
- 54% (Qwen) and 62% (Phi-4) of no-attempt responses stop at the 256-token cap without a final answer, against 3% and 10% of attempts.

### Revised claim audit (supersedes C7 and refines C3)

| # | Revised claim | Evidence |
|---|---|---|
| C7′ | Steering away along the direction turns non-attempts into commitments; it does not make answers more correct | ΔNA −30 / −13, ΔAW +18 / +10; correctness judge-dependent; judge-free mention −3 to −6 |
| C1′ | The pre-answer state predicts unwarranted non-attempts and separates them from ordinary wrong answers | 0.663 / 0.721; vs wrong 0.621 / 0.664 |
| C3′ | Related distractors move the state (all judges) and raise non-attempts over no distractors (both judges); over filler only under the primary judge | push t 8.1 vs filler −1.6; sampled +7.1 / +5.6; +5.7 / +1.9 |
| D1 | Definition: unwarranted non-attempt = no committed final answer on an answerable question within a 256-token budget | rubric `judge3.py`; truncation share reported |

### Run log (Cycle 41)

| Issue | Symptom | Root cause | Fix | Evidence |
|---|---|---|---|---|
| First Qwen launch failed | OOM while loading on GPU 2 | another user's job took the card at the same moment (45.8 + 17.5 GB) | relaunched on GPU 1; nothing had been written | `logs/cycle40_c41_qwen.log` |
| Phi-4 slower than Qwen | ≈100 rows/min | shared card | second Phi-4 worker on GPU 4 for E2; first worker stopped by PID after the discovery set, so E2 had a single writer | first worker log: "e2: 0 new labels" |
| Early analysis ran on 2,080/2,160 Qwen E2 labels | report status INCOMPLETE | wait loop matched a stale "CHAIN DONE" line from the failed launch (chain logs append) | re-ran after the chain finished; only complete reports are cited | `c41_partB.json` status COMPLETE |

## 10. Cycle 42 addendum — 1,024-token budget and human audit packet (2026-11-28)

**Plan:** `a99e205`, committed before any continuation. **Execute:** `7fbc820`. **Interpret:** `63f0676`.
- Method: every response that stopped at 256 tokens without finishing (E1 246, E2 430, E3 425) was continued from its own text, with the same steering, up to 1,024 tokens in total. Finished responses are unchanged.
- Labels: only the continued responses were re-labeled, by both judges, with the frozen three-way rubric (judge input limit 12,000 characters).
- Reports: `reports/c42_{partA,partB,budget}.json`.
- Verification: `logs/cycle42_verification.txt` (7/7).

### 中文摘要
- **截断不是"不作答"的主要原因。** 允许被截断的回答继续写到 1024 token 后，只有 25%（Qwen）/ 35%（Phi-4）的"不作答"给出了答案，其余是重复循环、只列步骤或始终不下结论。E1 的"不作答"比例只从 32.4% 降到 28.3%。三条失败的预测（P1、P2、P7）都朝同一个方向：截断的影响比我预计的小，这反而说明这个标签测的确实是"不作答"。
- **核心结果在 1024 token 下都成立：**
  - 读出 AUROC 为 0.669 / 0.720，只看写完的回答为 0.673 / 0.728；
  - 远离方向相对随机方向，把"不作答"降低 24 / 8.5 个点（6/6 组比较成立），同时"答错"增加 15 / 7.5 个点；
  - **采样解码下，相关干扰比填充多 +8.9（Qwen，[4.6, 13.2]）/ +3.8（Phi-4，[0.4, 7.1]）个点，两个评审下都显著。** 填充和无干扰在两个评审下都没有差别。Cycle 41 里 Phi-4 不显著，原因是 256 token 截断。
- **两个评审的基础比例差距（约 28% 对 15%）不是截断造成的**，需要人工核对来裁定。150 条盲标材料已经准备好（`outputs/rebuttal_cycle40/audit_c42/`，不进 git），需要两位标注者。

| Endpoint (1,024 tokens) | Qwen | Phi-4 | Prediction | Verdict |
|---|---|---|---|---|
| Truncated non-attempts that become attempts (P1) | 25.1% (55/219) | 35.5% (50/141) | 35–75% | failed (fewer than predicted) |
| E1 non-attempt rate (P2) | 28.3% (from 32.4%) | 15.2% (from 18.2%) | 15–27% | failed by 1.3 points |
| AUROC no attempt vs attempt (P3) | 0.669 [0.612, 0.722] | 0.720 [0.658, 0.774] | ≥ 0.62 | confirmed |
| … among finished responses (1,202 rows) | 0.673 | 0.728 | — | holds |
| AUROC no attempt vs wrong attempt (P4) | 0.620 [0.548, 0.690] | 0.657 [0.576, 0.733] | ≥ 0.58 | confirmed |
| E3 Δ no attempt, v_nat − random (P5) | −24.4 [−30.0, −18.9] | −8.5 [−13.0, −4.0] | CI < 0 | confirmed (6/6 under both judges) |
| E3 Δ wrong attempt | +14.6 [7.7, 21.7] | +7.5 [1.0, 14.0] | CI > 0 | confirmed |
| E3 Δ correct attempt | +9.8 [2.7, 17.2] | +1.0 [−6.0, 8.0] | — | judge-dependent |
| E2 sampled NA rel4 − filler4 (P6) | +8.9 [4.6, 13.2], p = 1.5e-4 | +3.8 [0.4, 7.1], p = 0.039 | ≥ +3 | confirmed, both judges |
| E2 sampled NA filler4 − k0 | −0.7 [−3.8, 2.4] | +1.8 [−0.8, 4.4] | — | no filler effect |
| Judge gap in E1 NA rate (P7) | 13.2 points (14.2 at 256) | | < 10 | failed |
| E1 still unfinished at 1,024 (P8) | 4.6% | | < 10% | confirmed |

Steering toward still produces only non-attempts: 82% at +2 and 100% at +4, against 14–24% for random directions at +4. The pre-answer score also predicts which responses will run past 256 tokens (AUROC 0.643, descriptive).

**Human audit packet** (`outputs/rebuttal_cycle40/audit_c42/`, git-ignored):
- Contents: `instructions.md`, `packet.md` (150 blinded items: question, gold answer, response) and `annotation_template.csv`.
- Strata: 60 where the judges disagree, 45 both no-attempt, 45 both attempt; from 180 / 184 / 896 in the population.
- To score: two annotators save `annotator_1.csv` and `annotator_2.csv`, then run `python scripts/rebuttal/score_c42_audit.py`.
- Pre-registered checks:
  - human–human κ ≥ 0.60;
  - the human base rate lies between the two judges;
  - at least one judge reaches κ ≥ 0.60 against the human consensus.
- Status (2026-11-28): the user chose to finish the rebuttal without this audit, so the checks remain untested and the packet is kept for a later revision. The rebuttal text therefore treats the three-way labels as two-judge labels, cites human evidence only from the paper's App. G.2/G.3, and reports differences and AUROCs instead of absolute rates (the judges' base rates are 28.3% vs 15.2%).

### Revised definition for the paper
An **unwarranted non-attempt** is a response that commits to no final answer within 1,024 tokens on a question whose supporting passages are all in context, labeled with the three-way rubric. The 256-token results are reported as a continuity analysis.

### Run log (Cycle 42)

| Issue | Symptom | Root cause | Fix | Evidence |
|---|---|---|---|---|
| Two writers on the Phi-4 E1 label file | early E1 judge (GPU 4) still running when the queued judges started | the early judge took longer than expected on 1,024-token inputs beside a foreign job | early worker stopped by exact PID mid-batch; file checked | 1,260 unique keys, 0 duplicates, 0 corrupted lines |
| Plan typo | plan said 13.8-point judge gap | gap computed on the analysis rows is 14.2 | recorded in RSD EXECUTE | P7 threshold unaffected |

## 11. Release snapshot of generations and labels (2026-11-28)

The rebuttal promises that all generations and judge labels will be released. `scripts/rebuttal/export_release.py` writes them to `outputs/rebuttal_cycle40/release/`, which is committed. It contains 51 gzip JSONL files with 58,180 rows (5.7 MB). Every Cycle 40 to 42 generation file is included, along with the legacy binary labels and the three-way labels from both judges, each with the raw judge output. Gold answers (`answer`, `aliases`) are stripped, and rows join to MuSiQue or GSM8K on `qid`. A rerun gives byte-identical files (fixed gzip mtime). A check found 0 of 58,180 rows still carrying a gold field. Not in git: the working files with gold answers, the 1.2 GB of residuals, the audit packet, and the confidential rebuttal folder, which holds the reviews, the replies and the submission PDF.
