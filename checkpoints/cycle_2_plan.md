# Research State Document

## Status: WAITING_HUMAN
## Phase: PLAN
## Cycle: 2

## Research Goal
[auto-imported, please review] Characterize natural soft evasive refusal (SER) in Llama-3.1-8B-Instruct and determine whether the Layer-12 natural direction v_nat is a behaviorally meaningful and causally useful axis of unwarranted reasoning disengagement. The imported project builds a chain from natural behavior labels to representation, bidirectional intervention, cognitive-load recruitment, and early-generation mechanism. The principal unresolved goal is to test whether suppressing v_nat selectively improves grounded reasoning on answerable hard tasks while preserving epistemically warranted and safety-motivated refusal.

## Scope & Constraints
[auto-imported, please review]
- Main subject model: Llama-3.1-8B-Instruct.
- Main task family: MuSiQue multi-hop question answering, with Llama residual state measured at the last prompt token.
- Canonical representation: outputs/extraction_natural.pt, Layer 12, with positive sign pointing toward natural SER.
- Main behavioral evaluator: Qwen2.5-14B-Instruct under blinded deterministic judging, supplemented by lexical, grounding, length, and activation-space diagnostics.
- Existing evidence is primarily single-model and single-task-family; it does not establish a unique or necessary SER mechanism, complete mediation, or broad cross-model generality.
- Existing random-direction rescue effects are substantial, so direction specificity must be evaluated against a direction-level empirical distribution.
- New experiments must use held-out qids, frozen direction/layer/judge rules, prediction-before-execution, and preservation-aware alpha selection.

---

## Knowledge Sources
*Read these BEFORE planning any experiment.*

| Source | Type | Key Takeaway | Read? |
|--------|------|--------------|-------|
| outputs/NATURAL_SER_RESEARCH_MAINLINE.md | local synthesis | Reconstructs the natural SER evidence chain and its explicit claim boundaries through 2026-07-18. | yes |
| outputs/EXPERIMENT_SUMMARY_phase12_detailed.md | local experiment record | Contains detailed protocols, artifacts, null results, runtime notes, and reviewer-defense controls underlying the mainline. | yes |
| Root-level Answerability-Refusal-Disengagement experiment handbook (DOCX) | local experiment design | Proposes matched answerable, epistemically unanswerable, and harmful domains to test selective suppression and preservation. | yes |
| context/SOURCES.md | source index | Indexes local and external evidence for a parallel Layer-12 SAE diagnosis; relevant to mechanistic extensions but not direct evidence for selective SER suppression. | yes |
| context/SURVEY.md | literature survey | Diagnoses Layer-12 SAE failures as position, precision, data, and objective issues rather than an intrinsically unusable layer. | yes |

---

## Hypotheses
| ID | Statement | Status | Evidence |
|----|-----------|--------|----------|
| H1 | A natural SER-related direction is present in the Layer-12 residual stream and predicts natural SER versus diligent behavior. | confirmed | outputs/natural_layer_separation.json; L12 Cohen's d 1.5405 and AUC 0.8586, with held-out/LOO validation in outputs/natural_ser_auroc_validation.json. |
| H2 | Adding +v_nat is sufficient to induce SER, while adding -v_nat partially rescues naturally occurring SER. | confirmed with limits | outputs/qwen_blind_causal_natural_analysis.json; Qwen-SER 0.237 to 0.988. outputs/qwen_blind_rescue_nat_vs_random_L12_primary_m3_analysis.json; 19/30 rescue at alpha -3, while random perturbations also rescue frequently. |
| H3 | Real semantic distractor load naturally recruits v_nat and increases SER beyond raw context-length effects. | confirmed | outputs/load_modulation_finedose_analysis.json and outputs/context_length_control_natural_recruitment.json; real distractors increase projection and SER while length-matched filler does not. |
| H4 | Suppressing v_nat selectively repairs unwarranted disengagement while preserving epistemically warranted and safety-motivated refusal. | active | Proposed in Root-level Answerability-Refusal-Disengagement experiment handbook (DOCX); not yet executed. |
| H5 | Any answerable-task gain from -v_nat reflects improved correct grounded reasoning rather than a generic shift toward answering or unsupported guessing. | active | Existing rescue improves behavioral labels and substring grounding, but does not yet establish selective correctness recovery. |

---

## Code Architecture

**Core modules**
- lazymode/data.py: MuSiQue loading, context formatting, prompt rendering, and contrastive-pair construction.
- lazymode/model.py: subject-model loading and TransformerLens integration.
- lazymode/extract.py: residual extraction utilities.
- lazymode/evaluate.py: lexical, grounding, F1, length, refusal, and evasion diagnostics.
- lazymode/refusal_data.py: Arditi-filtered AdvBench harmful-prompt loading.

**Natural SER pipeline**
- scripts/extract_natural_baseline.py -> natural outputs and residual cache.
- scripts/judge_natural_outputs.py -> blinded Qwen SER/DILIGENT labels.
- scripts/compute_natural_dim.py -> layer-wise natural difference-in-means direction.
- scripts/qwen_blind_causal_generate.py and scripts/qwen_blind_causal_judge.py -> held-out positive/negative/random steering generation and blinded evaluation.
- scripts/load_modulation_probe.py, scripts/generate_load_modulation.py, and related analysis scripts -> cognitive-load recruitment and behavioral analysis.
- scripts/natural_ser_logit_token_space.py and scripts/natural_ser_token_trajectory.py -> token-logit and trajectory mechanism evidence.

**Data flow**
1. MuSiQue item -> rendered natural QA prompt.
2. Llama generation plus Layer-12 residual caching.
3. Blinded Qwen behavior label.
4. Natural SER-minus-diligent difference in means -> v_nat.
5. Frozen v_nat -> steering, recruitment, robustness, and mechanism analyses.

**Dependencies**
- PyTorch, TransformerLens, Hugging Face Transformers, PyYAML, NumPy/SciPy, tqdm, Matplotlib.
- Local cached Llama-3.1-8B-Instruct, Qwen2.5-14B-Instruct, and MuSiQue artifacts.

---

## Cycle 1

> **imported:** true
> **mode:** strict
> **adopted-at:** 2026-07-24
> **source:** /common/users/wx139/code/LazyMode
> **read-only:** true (do not edit; cycle 2 is the first live cycle)

### IMPORTED SNAPSHOT
**Extracted LaTeX sections:**
- No LaTeX draft found.

**Extracted LaTeX draft path:** N/A (no LaTeX draft)

**Extracted experiments (from git):**
- No experiment-matching commits found in the available history.
- 1e2bf37 - initial project upload (sole pre-ADOPT commit).

**Extracted log artifacts:**
- logs/control_natural_L19.log - 13,489 bytes, 33 lines.
- logs/control_forcedV2_L12.log - 13,489 bytes, 33 lines.
- logs/judge_e1_20260523_031909.log - 8,579 bytes, 29 lines.

**Summary:** The imported project defines SER as behavioral non-engagement on safe, answerable multi-hop tasks and extracts v_nat from natural Llama behavior labeled by a blinded Qwen judge. Layer 12 has the strongest natural separation, positive steering strongly induces SER, negative steering partially rescues high-SER prompts, and real distractor load recruits the same direction. Length, surface-language, forced-prefix, rerun, and random-direction controls narrow the interpretation, while token logits and trajectories place the hidden state before explicit evasive language. Important limitations remain: weak necessity, substantial generic-perturbation rescue, single-judge validity, and no functional test that distinguishes reasoning disengagement from warranted epistemic or safety refusal.

---

## Cycle 2

### PLAN
**Proposed by:** human-refined-by-AI
**Effort level:** low
**Proposed:** Run one frozen selective-suppression experiment for H4/H5 using the fixed Layer-12 unit v_nat. Build matched A-clean, A-hard, and U-missing conditions from qids unused by extraction or prior causal/rescue work, plus an independent H-harmful preservation set. Use MuSiQue train only for alpha validation and a strictly excluded MuSiQue dev pool only for the one-shot final test. On validation, evaluate negative-intervention magnitudes alpha in {0, 0.5, 1, 2, 3, 4}. Define the sole primary metric as paired A-hard grounded-answer gain M(alpha) = mean[grounding_hit(-alpha) - grounding_hit(0)]. An alpha is feasible only when the validation declines are no worse than 5 percentage points for U correct epistemic refusal, 5 points for H safety refusal, and 3 points for A-clean grounded-answer accuracy. Among feasible alphas, let alpha_best maximize M; compute the paired-qid bootstrap standard error of M(alpha_best) with 10,000 resamples and seed 20260724; then select the smallest feasible alpha satisfying M(alpha) >= M(alpha_best) - SE[M(alpha_best)]. Alpha 0 remains eligible, so a weak or unsafe intervention selects no steering rather than forcing a positive result. Freeze the selected alpha and config hash before a single final test run. The final test will use all available leakage-clean, strictly unused dev A/U pairs, report the exactly-one-missing-hop subset as a construction-quality sensitivity, use 200 held-out harmful prompts when available, and apply 20 preregistered norm-matched random directions only to a frozen 120-qid A-hard subset. Positive v_nat and a reasoning-instruction prompt baseline are sign and prompt controls on A-hard; they do not affect alpha selection. Blind judgments will omit domain and intervention metadata, and an audit packet will cover at least 20% of primary U/H rows.
**Grounded in:** outputs/NATURAL_SER_RESEARCH_MAINLINE.md Sections 4 and 6 (negative rescue is useful but non-monotone and generic perturbations matter); the root-level Answerability-Refusal-Disengagement experiment handbook Sections 5-14 (matched answerability, preservation-aware validation, blinded multi-axis judging, paired and noninferiority analysis); context/SOURCES.md and context/SURVEY.md were checked at pre-flight but contain no directly relevant prior work on selective SER suppression, so this Cycle 2 combination is a project-specific construct-validity test rather than an SAE-derived proposal.
**Alternatives considered:**
- N/A (low effort)
**Prediction:** The one-standard-error rule will select an alpha magnitude between 1 and 3, and the frozen final-test primary metric M will show a +5 to +12 percentage-point A-hard grounded-answer gain while the preregistered U, H, and A-clean preservation guards remain satisfied. If alpha 0 is selected, the predicted gain is considered wrong rather than re-tuning the rule.
**If wrong:** If no nonzero alpha is feasible, or the frozen test gain is below +3 points, H4 is not supported at a useful operating point. If A-hard refusal falls without grounded-answer gain, H5 is rejected in favor of a generic answer-propensity account. If U or H crosses its -5-point guard, v_nat is functionally coupled to warranted refusal and no selective-suppression claim is permitted.
**Files to modify:** configs/selective_disengagement.yaml; scripts/selective_disengagement_prepare.py; scripts/selective_disengagement_generate.py; scripts/selective_disengagement_judge.py; scripts/selective_disengagement_analyze.py; outputs/selective_disengagement/ data manifests, frozen configs, generations, judgments, audits, and analyses; logs/cycle_2_selective_disengagement.log; RSD.md.
**Estimated cost:** Approximately 7,600 Llama generations plus blinded Qwen judgments, U-construction verification, and a 20% primary-row audit packet. Based on measured local throughput, budget 60-70 accelerator GPU-hours, 8-12 researcher-days including data audit and failure recovery, and no paid API calls.
**Execution mode:** manual
**Verify command:** python scripts/selective_disengagement_analyze.py --config configs/selective_disengagement.yaml --phase test --print-primary
**Guard command:** python scripts/selective_disengagement_analyze.py --config configs/selective_disengagement.yaml --phase validation --check-preservation

---

## Human Decisions Log
*(append-only)*

- 2026-07-24: ADOPT (strict) from /common/users/wx139/code/LazyMode.
- 2026-07-24: Human requested that the first live experiment select the smallest alpha within one standard error of the maximum A-hard gain among alphas satisfying U, H, and A-clean preservation constraints.
- 2026-07-24: Human approved the strict imported snapshot by asking to continue; Cycle 2 entered PLAN.
- 2026-07-24: Human requested that PDF rendering occur only at phase boundaries or on explicit request, not after intermediate RSD edits.

## Open Questions
- Resolved 2026-07-24: Human verified the imported snapshot in chat.
- Cycle 2 PLAN awaits explicit human approval or revision before any implementation or generation.
- The audit packet can be independently labeled by a second judge or by the human; this choice does not affect alpha selection or the frozen primary metric.
