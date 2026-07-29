# Mechanistic Intervention and SAE Sources

Last updated: 2026-07-29

Scope: diagnosing and improving the Llama-3.1-8B-Instruct
`blocks.12.hook_resid_post` SAE, with special attention to the assistant
generation boundary used by the LM-E intervention.

| ID | Source | Type | Relevance | Status / notes |
|---|---|---|---|---|
| L1 | [`outputs/sae_instruct_l12_eval.json`](../outputs/sae_instruct_l12_eval.json) | Local result | Universal BatchTopK held-out result | EV = -2.9388 and mean L0 = 16.785 on 200 HotpotQA assistant-boundary activations. The reported Top-20 overlap is invalid as a dictionary-dissociation metric because the vectors contain fewer than 20 nonzeros. |
| L2 | [`outputs/sae_trailing32_eval.json`](../outputs/sae_trailing32_eval.json) | Local result | Position-specialized SAE result | All-position EV is 0.7443 on UltraChat and 0.7082 on HotpotQA; exact-boundary EV is 0.6454 and 0.3897, respectively. This isolates a position/source-specific failure rather than a general layer-12 failure. |
| L3 | [`outputs/sae_all_positions_diag.json`](../outputs/sae_all_positions_diag.json) | Local result | Position concentration diagnostic | 18,339/32,768 features fire over 64,262 ordinary positions, but only 87 fire on the 50 final positions. Confirms severe position dependence. |
| L4 | [`scripts/extract_trailing32_activations.py`](../scripts/extract_trailing32_activations.py) and [`lazymode/data.py`](../lazymode/data.py) | Local code | Defines the target activation distribution | The exact target is the last token produced by `add_generation_prompt=True`. Tokenizer inspection confirms it is token id 271, the `\n\n` following `<\|end_header_id\|>`, not the first semantic answer token. |
| L5 | [`scripts/train_instruct_sae_l12.py`](../scripts/train_instruct_sae_l12.py) and [`scripts/train_trailing32_sae.py`](../scripts/train_trailing32_sae.py) | Local code | Current recipes | Both default to SAE parameters in `bfloat16`. The universal recipe is 8x; the trailing-32 recipe is 4x. The trailing corpus has 480,000 rows and is replayed about 104 times in a 50M-sample run. |
| E1 | [Breaking the Block / FAST](https://arxiv.org/abs/2506.07691) | Primary paper | Exact instruct-model and layer evidence | Trains SAEs at Llama-3.1-8B-Instruct layers including layer 12. FAST preserves each instruction/dialogue independently, uses a deduplicated 4.76M-example instruction mixture, and improves general and special-token reconstruction over block training. |
| E2 | [Exact FAST Llama-3.1-8B-Instruct layer-12 JumpReLU checkpoint](https://huggingface.co/Geaming/Llama-3.1-8B-Instruct_SAEs/tree/main/FAST/blocks_12_hook_resid_post_8X_2048_jumprelu) | Primary model artifact | Closest public control | Exact hook, 8x width (32,768), 40.96M tokens, `float32`, no activation normalization, no prepended BOS, normalized decoder, geometric-median decoder bias, LR `7e-5`, 16k warmup, context 2048. Weights are public. |
| E3 | [andyrdt Llama-3.1-8B-Instruct BatchTopK SAEs](https://huggingface.co/andyrdt/saes-llama-3.1-8b-instruct) | Primary model artifact | Closest public BatchTopK family | Uses LMSYS-Chat-1M + Pile-Uncopyrighted + a small target/misalignment set; k in {32, 64, 128, 256}; layers 3, 7, 11, 15, 19, 23, 27. No exact layer 12. |
| E4 | [andyrdt layer-11 k=64 config](https://huggingface.co/andyrdt/saes-llama-3.1-8b-instruct/blob/main/resid_post_layer_11/trainer_1/config.json) | Primary configuration | Adjacent-layer BatchTopK recipe | 131,072 latents (32x), LR `1e-4`, 244,140 steps, output batch 2,048, about 500M activation samples, 1,000-step warmup, decay beginning at 80% of training, AuxK 1/32. |
| E5 | [andyrdt layer-11 k=64 evaluation](https://huggingface.co/andyrdt/saes-llama-3.1-8b-instruct/blob/main/resid_post_layer_11/trainer_1/eval_results.json) | Primary result | Broad-token quality reference | FVE = 0.73994, L0 = 59.12, cosine = 0.88549, fraction alive = 0.80948, CE loss recovered = 0.99553 on 200 sequences of length 1,024. Not directly comparable to the local exact-boundary slice. |
| E6 | [BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410) | Primary paper | Explains capacity allocation | BatchTopK fixes average batch sparsity, allowing different tokens to receive different numbers of latents. Therefore `k=64` is not a per-token requirement, and a special boundary token can legitimately receive much less than 64. |
| E7 | [SAE Lens training guide](https://github.com/decoderesearch/SAELens/blob/main/docs/training_saes.md) | Primary documentation | Implementation best practices | Explicitly warns that SAEs often train poorly with `dtype="bfloat16"`; recommends comparing quality. Also documents BatchTopK-to-JumpReLU inference conversion and reports better SAE performance with larger contexts. |
| E8 | [SAEBench](https://arxiv.org/abs/2503.09532) and [official code](https://github.com/adamkarvonen/SAEBench) | Primary paper/code | Evaluation design | Recommends comparisons over a sparsity range and shows proxy reconstruction/sparsity metrics do not reliably imply downstream quality. Moderate L0 around 50–150 is often a useful operating range, not a universal acceptance rule. |
| E9 | [Are Sparse Autoencoder Benchmarks Reliable?](https://arxiv.org/abs/2605.18229) | Primary audit | Current evaluation caution | Finds substantial noise and weak discriminability in several SAE benchmarks; recommends reporting core MSE/EV/KL/CE metrics and regards SAE-probes as the strongest audited downstream metric. |
| E10 | [Scaling and Evaluating Sparse Autoencoders](https://arxiv.org/abs/2406.04093) | Primary paper | TopK scaling reference | Establishes TopK scaling and reconstruction/sparsity evaluation practices; useful for width and token-budget sweeps, but not instruct-specific. |
| E11 | [Llama Scope](https://arxiv.org/abs/2410.20526) | Primary paper | Llama-3.1 width/context reference | Large 32K/128K SAE families on Llama-3.1-8B Base. Useful for scale and generalization, but the base-model distribution is not a substitute for instruct/chat activations. |

## Selective and temporal activation steering

| ID | Source | Type | Relevance | Status / notes |
|---|---|---|---|---|
| L6 | Cycle 5 selective-suppression result in [`RSD.md`](../RSD.md) | Local preregistered result | Direct motivation for conditional steering | Global Layer-12 subtraction improves A-hard correct-and-grounded answering by 11.67–16.67 points at moderate doses, but every nonzero dose violates at least one U/H/A-clean preservation guard. Alpha 0 is frozen and final test is closed. |
| A1 | [Programming Refusal with Conditional Activation Steering (CAST)](https://arxiv.org/abs/2409.05907) | Primary paper | Input-conditional activation intervention | CAST uses prompt activation patterns to apply or withhold a steering vector without weight optimization. It directly supports testing a frozen prompt-state gate rather than applying v_nat indiscriminately. |
| A2 | [When is Your LLM Steerable? (ASTEER)](https://arxiv.org/abs/2606.11599) | Primary paper | Early-generation trajectory diagnosis | Hidden-state features from the first few decoding steps predict under-steering, success, and over-steering at about 0.7 macro-F1 on unseen concepts. This motivates preregistered first-4/8/16-token windows and early-state diagnostics. |
| A3 | [Prompt-Activation Duality / GCAD](https://arxiv.org/abs/2605.10664) | Primary paper | Token-level gating and cumulative intervention risk | Identifies KV-cache contamination as a mechanism by which local residual steering accumulates, and reports better long-horizon control from token-level gated attention interventions. The task differs from single-turn QA, so it motivates a risk diagnostic rather than validating this project's method. |
| A4 | [pyvene](https://arxiv.org/abs/2403.07809) | Primary paper and library | Position-specific intervention implementation | Provides a general framework for static or trainable interventions on selected model components and positions. It establishes feasibility but supplies no selectivity result for answerability/refusal. |
| A5 | [Adaptive Activation Steering (ACT)](https://arxiv.org/abs/2406.00034) | Primary paper | Adaptive intervention intensity | Adjusts steering intensity by input/category for truthfulness. It supports evaluating adaptive magnitude, while its category-specific vectors and truthfulness benchmarks do not establish preservation of epistemic or safety refusal. |
| A6 | [Steering Language Models With Activation Engineering (ActAdd)](https://arxiv.org/abs/2308.10248) | Primary paper | Static activation-addition baseline | Establishes lightweight inference-time activation addition and off-target evaluation. Cycle 5 shows why this project's next step must explicitly test position and condition rather than assume a static vector is selective. |
| A7 | [RISER](https://arxiv.org/abs/2601.09269) | Primary paper | Learned adaptive reasoning router | Dynamically composes reasoning vectors with a reinforcement-learned router and reports 3.4–6.5 percent average accuracy gains. It is a higher-cost alternative reserved for later work because it changes both direction selection and routing simultaneously. |

## Retrieval notes

- The FAST paper links `https://github.com/Geaming2002/FAST`, but that URL
  returned 404 on 2026-07-24. The paper and Hugging Face checkpoints remain
  accessible, so the method and exact trained artifact are usable even though
  the claimed code release is currently unavailable.
- External numbers should only be compared on matching distributions. In
  particular, broad-token FVE from E5 is not an acceptance threshold for the
  local token-271 assistant-boundary slice.
