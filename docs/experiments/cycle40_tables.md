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

