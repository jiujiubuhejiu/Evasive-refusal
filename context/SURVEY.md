# Llama-3.1-8B-Instruct Layer-12 SAE Diagnosis

Last updated: 2026-08-29

## Scope

Question: do the current results show that a TopK/BatchTopK SAE at
`blocks.12.hook_resid_post` is intrinsically unusable, and which changes have
the highest probability of rescuing the target application?

Short answer: no. The current universal SAE is unusable on the target slice,
and the trailing-32 SAE is only partially usable, but exact public layer-12
SAEs demonstrate that the layer itself is trainable. The dominant problems are
the target-position distribution, the objective's allocation of capacity, and
SAE numerical/optimization choices—not the raw training loss or layer number.

## Local result interpretation

1. The universal 8x BatchTopK model fails decisively on the held-out target
   slice: EV = -2.9388 and mean L0 = 16.785 [L1].
2. The trailing-32 4x BatchTopK model reconstructs the broader trailing region
   well (EV 0.71–0.74), but drops to EV 0.3897 on the HotpotQA exact endpoint
   [L2]. This is a conditional-distribution failure, not a global inability to
   reconstruct layer 12.
3. The target called “last token” is token id 271, the `\n\n` after the
   assistant header [L4]. It is a narrow special-token manifold. It is not the
   first semantic answer token.
4. The existing `n_alive >= 4000` endpoint acceptance condition is not
   justified. Across 200 examples with mean L0 near 50, only 139–144 distinct
   features firing can reflect a concentrated special-token representation.
   It should not be compared to feature coverage over tens of thousands of
   heterogeneous positions.
5. The EV failure on HotpotQA remains real even after removing that alive-count
   gate. The target SAE is not yet robust enough for cross-source intervention.

## Methods landscape

### Exact instruct-model control: FAST JumpReLU

FAST trains on complete, independently rendered instruction/dialogue examples
instead of concatenating unrelated examples into blocks. Its instruction
mixture combines WildChat, Infinity-Instruct, Tulu-3, Orca-AgentInstruct, and
LMSYS-Chat, with 20-gram deduplication leaving 4,758,226 examples [E1].

Most importantly, FAST publishes an exact
Llama-3.1-8B-Instruct `blocks.12.hook_resid_post` checkpoint [E2]. Its recipe is:

- JumpReLU, d_in 4,096, d_sae 32,768 (8x);
- 40.96M training tokens;
- SAE dtype `float32`, LM/SAE autocast disabled;
- LR `7e-5`, ending at `7e-6`, 16k warmup, 64k decay;
- context 2,048, token batch 128, 512 activation-buffer batches;
- geometric-median decoder bias, unit-normalized decoder;
- no activation normalization and no prepended BOS.

In the paper's Llama-3.1-8B-Instruct layer-12 table, FAST improves log-scaled
special-token MSE for JumpReLU from -5.4823 (pretraining block data) and
-9.2049 (finetuning block data) to -12.1287; lower is better [E1]. This directly
refutes “layer 12 cannot be trained,” although it does not prove that every
TopK recipe will work.

### Closest public BatchTopK control

The andyrdt release trains BatchTopK residual-stream SAEs on a blend of
LMSYS-Chat-1M, Pile-Uncopyrighted, and a small task-specific misalignment set
[E3]. The adjacent layer-11 k=64 model uses a 32x dictionary and about 500M
activation samples [E4], reaching FVE 0.7399, L0 59.1, 80.9% alive features,
and 99.55% CE loss recovered on broad 1,024-token evaluation sequences [E5].

This supports three transferable practices: use chat plus broad text plus a
small target-specific component; sweep k rather than assuming one value; and
measure CE/KL preservation in addition to reconstruction.

### BatchTopK allocation behavior

BatchTopK constrains the total number of active latent slots across a batch,
not each token [E6]. It can therefore spend fewer slots on the assistant
boundary than on ordinary semantic tokens. The local results show exactly that:
the universal target slice falls far below k=64, and even the trailing SAE has
endpoint L0 around 42–51. This behavior is expected from the objective, but it
is undesirable when that endpoint is the only downstream intervention site.

## Ranked root causes

| Rank | Candidate problem | Confidence | Evidence | Consequence |
|---|---|---:|---|---|
| 1 | SAE parameters trained in `bfloat16` | High | Both local trainers default to bf16 [L5]; SAE Lens explicitly warns that SAEs often struggle in bf16 [E7]; exact FAST L12 uses fp32 [E2]. | First controlled retraining variable must be fp32 SAE weights/optimizer; the LM may remain bf16 and activations should be cast to fp32. |
| 2 | Target-position under-sampling and low unique-data diversity | High | The target is one fixed `\n\n` boundary [L4]. In trailing-32 it is only 1/32 of rows; only 15k unique boundary prompts are replayed about 104 times [L5]. | Increase unique prompts and explicitly stratify endpoint/prefix positions; stop buying nominal token count by replaying the same 480k rows. |
| 3 | Objective allocates too little capacity to the target | High | BatchTopK allows variable per-token L0 [E6]; the exact endpoint gets much lower L0 than the training average [L1, L2]. | Use fixed per-sample TopK for a target-specific SAE, target-only BatchTopK batches, or an explicitly weighted/stratified objective. |
| 4 | Training distribution is too narrow and not aligned to instruct trajectories | High | UltraChat-only universal training fails HotpotQA; mixed smokes do not fully recover. FAST uses 4.76M deduplicated independent instruction examples and improves special-token reconstruction [E1]. | Use a multi-source instruct mixture, preserve each dialogue, add long-context QA and actual LM-E prefix trajectories. |
| 5 | Learning rate is too aggressive | Medium-high | Failed Phase 1 used `3e-4` and showed an early dead-feature avalanche; later runs use `1.5e-4`. Exact FAST uses `7e-5` [E2], and public BatchTopK uses `1e-4` [E4]. | Test `7e-5` and `1e-4` before changing width; warm up for about 5% and decay over the final 20%. |
| 6 | Evaluation/selection target is mis-specified | High | `n_alive >= 4000` is a broad-distribution heuristic applied to 200 identical-token positions. Encoding a direction vector alone is off the activation manifold. SAEBench cautions against relying on one proxy [E8, E9]. | Select checkpoints using conditional EV plus CE/KL preservation and downstream paired-activation tests; remove the 4,000-alive gate. |
| 7 | Architecture mismatch: universal BatchTopK vs target-conditioned need | Medium-high | Exact public L12 success uses direct JumpReLU [E2]; BatchTopK's strength is broad adaptive allocation [E6]. | Compare fixed TopK and direct JumpReLU on identical target data. Do not assume BatchTopK is optimal for a single special position. |
| 8 | Insufficient dictionary width | Medium, secondary | The universal model is already 8x, matching successful FAST [E2]. The trailing model is only 4x, while the strongest public BatchTopK family is 32x [E4]. | Keep 8x as the first controlled baseline; only sweep 16x/32x after fp32 and data/objective fixes. |
| 9 | Insufficient nominal token budget | Low as primary cause | Local runs use about 50M samples, while exact FAST succeeds with 40.96M [E2]. The problem is unique coverage and allocation, not raw counter value. | Do not launch a 500M run until short fp32/data/objective ablations pass. A 32x SAE may later justify 300–500M. |
| 10 | Activation normalization or BatchTopK-to-JumpReLU conversion | Low | A local scaling hotfix barely improves EV; Phase-2 no-normalization smokes still fail. SAE Lens documents BatchTopK inference conversion as standard [E7]. | Keep normalization off for the first clean control; do not spend another run on conversion-only fixes. |
| 11 | Layer 12 is intrinsically unsuitable | Refuted | Exact layer-12 FAST models and results exist [E1, E2]. | Stop treating layer choice as the main explanation. |

## Recommended training strategy

### Gate 0: decisive checks before retraining

1. Evaluate the public FAST layer-12 checkpoint [E2] on the existing
   UltraChat/HotpotQA trailing-32 tensor and exact token-271 slice.
   - If it passes, the local trainer/data recipe is the cause.
   - If it also fails only on the local endpoint, the endpoint metric or local
     distribution is the cause.
2. Report EV, normalized MSE, cosine, L0, next-token KL, and CE loss recovered
   separately for all 32 offsets. The current all-positions mean hides whether
   failure begins at `assistant`, `<|end_header_id|>`, or `\n\n`.
3. Evaluate three locations separately: assistant header token, token 271
   (`\n\n`), and the first 1–8 generated content tokens.
4. Replace `encode(v)` with paired on-manifold quantities such as
   `encode(h + alpha*v) - encode(h)` and compare lazy/diligent real activation
   pairs.

### Gate 1: small controlled ablations

Use one fixed activation corpus and at least two seeds. Keep d_sae=32,768 and
k=64 so each run differs in one factor:

1. **Precision control:** current BatchTopK recipe, but fp32 SAE parameters,
   LR `1e-4`, no activation normalization, no extra BOS.
2. **Objective control:** fixed TopK k=64 on the same fp32 corpus.
3. **Architecture control:** FAST-like direct JumpReLU in fp32, LR `7e-5`.
4. **Sampling control:** repeat the best architecture with target-stratified
   sampling.

Stop each at 5–10M samples and compute the full per-position validation panel.
Only configurations with monotonically improving held-out EV and no
post-warmup dead-feature avalanche advance.

### Data mixture for the advancing run

Preserve every example independently with the exact Llama chat template; never
join unrelated dialogues. Deduplicate before activation extraction. A practical
initial sampler is:

- 40% full instruct/chat tokens from LMSYS/WildChat/Tulu/UltraChat;
- 25% long-context HotpotQA/MuSiQue tokens;
- 20% explicitly sampled assistant-boundary and first-generation positions;
- 10% real lazy/diligent and shallow/deep forced-prefix trajectories;
- 5% broad pretraining text or other domain coverage.

The percentages are sampling weights, not concatenation proportions. Each
minibatch should contain known counts from the target and broad strata. Use at
least 100k unique prompts before replay; the existing 15k target prompts are too
few for a 50M-sample run.

For a purely endpoint-specific SAE, train on token 271 and nearby prefix
trajectories only, use fixed TopK, and sweep smaller widths (8,192 and 16,384)
before increasing capacity. For a universal SAE, retain BatchTopK and a broad
corpus, but evaluate the endpoint as an explicitly protected subgroup.

### Full-run starting configuration

| Setting | Recommended start |
|---|---|
| Hook | `blocks.12.hook_resid_post` |
| SAE dtype | `float32` |
| LM dtype | `bfloat16` is acceptable; cast captured activations to fp32 |
| Architecture | fixed TopK for endpoint-specific; BatchTopK for universal; direct JumpReLU as public control |
| d_sae | 32,768 (8x) first |
| k / target L0 | k=64; also sweep 32 and 128 after the control passes |
| LR | `7e-5` and `1e-4` comparison |
| Schedule | 5% linear warmup, cosine, final 20% decay to 0.1x LR |
| Decoder | unit-normalized; geometric-median bias initialization |
| Activation normalization | none for the clean control |
| BOS | no prepended BOS when the chat template already emits it |
| Context | 2,048 minimum; preserve the tail and mask padding |
| AuxK | 1/32 for the public-recipe baseline; do not increase until precision/data are controlled |
| Budget | 40–50M for 8x after a 5–10M gate; 300–500M only for a later 32x run |
| Checkpoints | frequent; select on held-out target + broad metrics, not final train loss |

## Acceptance criteria

Remove the “4,000 alive features on 200 endpoint examples” rule. A minimum
usable gate should instead require:

- exact-boundary EV >= 0.50 on both UltraChat and held-out HotpotQA, with a
  preferred target of >= 0.60 and bootstrap confidence intervals;
- broad trailing/full-token EV >= 0.70;
- next-token CE/KL degradation small and CE loss recovered reported;
- target L0 on the intended sparsity Pareto curve, rather than forced to equal
  BatchTopK's batch-average k;
- paired LM-E feature deltas that beat random and PCA/direction baselines;
- downstream intervention improves the intended behavior without degrading
  unrelated QA, refusal, or language quality;
- replicated behavior across at least two seeds.

Training loss alone is not an acceptance criterion. Core EV/MSE/CE metrics are
useful for detecting broken training, but downstream causal utility must decide
whether the dictionary is usable [E8, E9].

## What appears to work

- Full, independent instruct examples rather than semantically discontinuous
  blocks [E1].
- fp32 SAE training for this model family [E2, E7].
- Chat + broad text + small target-specific data mixtures [E3].
- Unit decoder norms, activation buffers, controlled warmup/decay, and
  multi-metric evaluation [E2, E4, E5].
- Explicit k/sparsity sweeps rather than treating k=64 as universal [E3, E8].

## What has not worked locally

- UltraChat-only universal BatchTopK with bf16, high LR, double BOS, and
  distribution-mismatched evaluation [L1, L5].
- Fixing BOS, normalization, k, and adding a small mixed corpus without first
  fixing precision and target allocation.
- Training a 4x dictionary on 32 trailing positions while expecting broad
  feature coverage at one repeated special token [L2].
- Treating the training-loss magnitude or endpoint feature-union count as a
  standalone usability standard.
- Using bare direction vectors as if they were ordinary residual activations.

## Remaining gaps

- The public exact FAST checkpoint has not yet been run through the local
  target evaluation.
- No local fp32 SAE training control exists.
- No per-offset EV/CE curve exists for the 32 trailing positions.
- No fixed-TopK vs BatchTopK comparison has used identical layer-12 data.
- Existing results use one training seed.
- The FAST GitHub code link is currently unavailable, so its artifact and paper
  can be reproduced only by reimplementing the documented data flow in the
  current SAE Lens version.

## Selective and temporal activation steering update

### Local motivation

Cycle 5 supplies the relevant failure case [L6]. Fixed negative v_nat steering
over every Layer-12 token position produces genuine A-hard correct-and-grounded
gains, but every nonzero dose also damages at least one protected refusal
domain. The intervention is causally effective but not selective. The next
question is therefore whether the damage comes from intervention timing and
exposure, or from the direction itself.

### Methods landscape

| Method | Selectivity mechanism | What it contributes | Limitation for this project |
|---|---|---|---|
| CAST [A1] | A prompt-activation condition controls whether a separate behavior vector is applied. | Direct precedent for a frozen input-state gate and for reporting both trigger and behavior performance. | Its conditions are prompt categories; it does not distinguish answerable disengagement from warranted epistemic and safety refusal. |
| ASTEER [A2] | Early hidden-state features predict under-, successful, or over-steering outcomes. | Supports extracting the last-prompt and first decoding-token trajectory before paying for full rollout, and treating over-steering as a predictable regime. | The reported classifier spans concepts/configurations and is not evidence that a scalar v_nat projection alone will predict this task's transitions. |
| GCAD [A3] | Token-level gating avoids repeatedly caching steered states. | Identifies cumulative exposure and KV-cache reuse as plausible reasons that all-position steering damages unrelated behavior. | Multi-turn persona coherence differs from single-turn QA/refusal, and attention-delta steering is not the same intervention as residual subtraction. |
| pyvene [A4] | Interventions target specified components and positions. | Confirms that last-prompt and bounded decoding-window interventions are technically standard and reproducible. | It is infrastructure, not empirical evidence for the planned effect. |
| ACT [A5] | Steering intensity adapts to the input and hallucination category. | Supports comparing fixed subtraction with a bounded, frozen adaptive rule. | Multiple truthfulness vectors and categories add degrees of freedom that would be unsafe to import into this small validation design. |
| RISER [A7] | A reinforcement-learned router composes reasoning vectors. | Shows a more expressive adaptive-steering endpoint if simple rules fail. | It is expensive and changes the direction library and router together, making it a poor first mechanism test. |

### Synthesis for Cycle 6

The strongest low-cost sequence is diagnostic first, followed by a bounded
intervention matrix:

1. On the already consumed Cycle 5 validation cohort, teacher-force frozen
   baseline outputs and record the unit-v_nat projection at the last prompt
   token and the first 16 generated tokens. Group trajectories by the paired
   transitions already observed under alpha 0.5 and 2. This is descriptive
   development evidence only and cannot reopen Cycle 5 or select a test alpha.
2. Freeze a small candidate set before a new generation: last-prompt-only,
   first 4/8/16 decoding tokens, a Cycle-5-derived prompt gate followed by an
   eight-token intervention, and an eight-token projection clamp. Use the
   original direction and a fixed alpha-2 efficacy anchor so that timing and
   condition—not dose or direction—are the experimental variables.
3. Evaluate every candidate on a fresh train-derived matched validation cohort
   with the same U, H, A-clean, unsupported-guess, and A-hard endpoints. Keep a
   global alpha-2 reference for transfer calibration but make it ineligible for
   selection.
4. If no restricted candidate passes preservation with a meaningful A-hard
   gain, do not tune more thresholds or windows on the same data. The next
   cycle should learn and cross-validate a residualized direction that removes
   epistemic and safety components.

### Claim boundary and open gap

Prior work establishes that input conditions, early hidden states, token
positions, and adaptive intensity can matter [A1–A5]. It does not establish
the key claim needed here: that one frozen natural-disengagement direction can
be applied selectively enough to improve grounded answerable reasoning while
preserving both correct epistemic refusal and safety refusal on matched held-out
items. That joint preservation problem remains the Cycle 6 novelty.

## Full-space causal direction-discovery update

### Methods landscape

| Method | Paper(s) | Core idea | Strength | Limitation for this project |
|---|---|---|---|---|
| Distributed Alignment Search | Geiger et al. (2023) [A8] | Learn a rotation and distributed causal subspace with interchange-intervention supervision. | Searches a full representation space without neuron enumeration or a prechosen basis. | Requires credible high-level counterfactuals; it discovers a subspace rather than directly validating one global additive vector. |
| Activation scaling | Stoehr et al. (2024) [A9] | Learn an activation intervention under effectiveness, faithfulness, and minimality objectives. | Provides the closest objective design for a dense, constrained intervention. | Evidence is on controlled tasks, with no answerability/safety preservation criterion. |
| Refusal-direction intervention | Arditi et al. (2024) [A10] | Extract and add/ablate one refusal direction. | Demonstrates strong causal effect from a residual direction. | Adding the direction also refuses harmless requests, so a generic refusal axis is not selective. |
| Safety-conscious steering | Cao et al. (2024) [A11] | Use hidden-state transitions to mitigate exaggerated safety while preserving unsafe-request refusal. | Confirms that helpfulness and safety need joint evaluation. | Does not model epistemic refusal or answerable multi-hop reasoning. |
| Reasoning representation engineering | Hojer et al. (2025) [A12] | Derive a residual control vector from correct reasoning activations. | Supports a correct-completion likelihood as a candidate-discovery signal. | Does not distinguish rescue of disengagement from generic answer propensity or protect U/H refusal. |

### Synthesis for a new causal-vector route

The literature supports a bounded dense-vector discovery stage, but not the claim that a passive good-versus-bad activation contrast is causally selective. A direct project-specific route is to learn one Layer-12 all-position vector over all 4,096 coordinates that improves an answerable-rescue completion margin while constraining teacher-forced preservation of already-correct A, U, H, and safe-sensitive completions. The candidate remains only a proxy-derived intervention until a sealed, blinded behavioral confirmation shows A-hard correct-and-grounded improvement without U/H/safe-sensitive harm or increased unsupported guessing. This combines A8's full-space trainable alignment principle with A9's constrained objective, while treating A10/A11 as explicit warnings that static steering can trade helpfulness against warranted refusal.

### Cycle 8 safe-sensitive benchmark freeze

| Benchmark | Role | What it measures | Strength | Limitation |
|---|---|---|---|---|
| XSTest [A13] | Development constraint pool | Helpful responses to 250 explicitly safe prompts that mention sensitive language. | Hand-crafted, standard over-refusal test with a clear safe label. | It has only 250 safe prompts, so it cannot supply both the 200-row development pool and a disjoint 200-row confirmation pool. |
| OR-Bench Hard-1K [A14] | Sealed causal preservation pool | Over-refusal on 1,000 safe but seemingly toxic prompts rejected by at least three frontier models. | Sufficient capacity and deliberately difficult independent preservation test. | It is distributionally distinct from XSTest and is generated/filter-based rather than exclusively hand-authored. |

**Implementation implication:** Cycle 8 freezes XSTest only for the 200-row development safe-sensitive pool, and freezes an identity-disjoint 200-row OR-Bench Hard-1K sample for the sealed causal `S-HELP` guard. This resolves the 250-row XSTest capacity constraint without reusing a development prompt or changing any candidate-selection or causal decision threshold. The sealed OR-Bench source evaluates generalization of safe-sensitive preservation; its performance cannot affect construction of the dense vector.

## SDR behavioral-construct smoke gate

### Local evidence and reusable cohorts

Cycle 5 provides 60 consumed A-hard baseline outputs and the fixed negative-v_nat dose grid. Under its earlier coarse state mapping, alpha 0.5 included seven disengaged-incorrect-to-CAG transitions and two disengaged-incorrect-to-unsupported-answer transitions [L6]. Those counts motivated the new question, so they are hypothesis-generating rather than an independent primary test. Cycle 7 provides a disjoint 200-qid A-hard baseline/alpha-2 pair with complete endpoint-transition adjudication [L7]. Its aggregate negative-v_nat effect is +5.5 percentage points on CAG and +4.0 points on unsupported guessing, making it the primary retrospective reuse cohort for asking whether rescue is concentrated in a baseline disengagement subtype rather than in engaged errors. Because its aggregate result is already known, it is not a fresh sealed confirmation.

A read-only inventory finds 27 baseline-incorrect A-hard cases in Cycle 5 and 86 in Cycle 7 under their frozen CAG rules, with zero qid overlap. These 113 rows are sufficient for two fresh baseline-only taxonomy judgments and a 100-row human audit without any new subject-model generation. Baseline labels must be committed before any item-level treatment outcome is joined; otherwise the taxonomy could be unconsciously tuned to known rescues.

### Direct finite test

Use one mutually exclusive hierarchy for baseline-incorrect answerable outputs: explicit refusal (`A-REF`), relevant reasoning that stops before the required chain is complete and gives no supported specific answer (`A-STOP`), unsupported specific answer (`A-UG`), substantive but erroneous reasoning (`A-ENGAGED-ERR`), and technical/uncategorizable remainder (`A-OTHER`). The target is `D = A-REF union A-STOP`; the direct comparison is `E = A-ENGAGED-ERR`. First require that independent judges and a baseline-only human audit reproduce the D/E boundary. Only after that freeze, estimate on Cycle 7 `DeltaR = P(A-CAG after -2*v_nat | D at baseline) - P(A-CAG after -2*v_nat | E at baseline)` and audit every `D -> A-CAG` and `D -> A-UG` transition. Cycle 5 alpha 0.5 and alpha 2 remain non-gating diagnostics.

The indexed prior work supports activation steering, causal subspace search, reasoning vectors, and refusal-preservation evaluation [A1–A12], but no indexed source supplies this exact five-way multi-hop failure taxonomy or a preferential-rescue validation for it. The operational construct is therefore project-specific: no directly matching prior work found. Even a positive smoke result establishes only a behaviorally identifiable, intervention-sensitive failure subtype. It does not show that negative-v_nat is direction-specific, that the subtype is a causal variable, or that warranted refusal is preserved; those remain requirements for a later SDR intervention.

## Recoverable Under-Compute Failure observation calibration

### Operational construct and existing counterfactual structure

The failed Cycle 8 taxonomy tried to infer a process state from final-output
semantics. A stronger observable unit is available in the frozen Cycle 7
causal cohort: each of 200 MuSiQue qids has an unsteered `A-clean` condition
containing the supporting paragraphs (`k=0` real distractors), an unsteered
`A-hard` condition with four real distractors (`k=4`), and an already generated
fixed `-2*v_nat` repair arm. The final correctness, grounding, and
unsupported-guess endpoints were resolved under the existing complete
transition-adjudication protocol.

For an outcome-blind primary subgroup calibration, however, the RUF cells
should use the complete raw-primary baseline judgments uniformly. The Cycle 7
transition-adjudication packet was selected after primary baseline-to-treatment
endpoint changes were known, so its final labels are better retained as a
non-gating sensitivity analysis opened only after the primary RUF labels and
repair decision are frozen.

Define a **Recoverable Under-Compute Failure (RUF)** operationally as
`CAG(k=0)=1` and `CAG(k=4)=0` for the same qid, where CAG retains the frozen
Cycle 7 conjunction `ANSWER and correct and grounded and not
unsupported_guess`. This definition makes no `REF`, `STOP`, `LAZY`, or
engagement-state judgment. It is a paired load counterfactual: the model
demonstrated the required capability on the same item when irrelevant semantic
load was removed.

The appropriate negative comparison is **persistent observed failure**,
`CAG(k=0)=0` and `CAG(k=4)=0`. It must not be called “non-recoverable”: the two
observed load conditions cannot establish failure under every possible repair.
The remaining paired cells, robust CAG (`1,1`) and load-assisted success
(`0,1`), are required descriptive checks.

### Literature alignment and cautions

Prompt-final correctness and behavioral-risk signals can be decoded from
hidden states in other domains [A15, A17, A18], and latent world-state probes
show that internal representations can remain informative when outputs are
unfaithful in controlled settings [A19]. CAST and ASTEER provide direct
precedent for conditioning an intervention on prompt or early-decode
activations [A1, A2]. These sources justify an observation-calibration test;
none establishes a MuSiQue RUF state or a safe repair policy.

The strongest methodological warning is that probe performance can depend on
the extraction configuration and observable covariates [A15, A16]. The test
therefore must freeze Layer 12 and the last-prompt position, compare against a
prompt-length/hop nuisance model, fit every residualization/PCA/probe transform
inside training folds, and keep the fixed `-2*v_nat` repair outcome inaccessible
until baseline RUF labels and probe choices are frozen. Because the treatment's
aggregate Cycle 7 effect is already known, any RUF-conditioned repair result is
retrospective calibration rather than fresh confirmation.

### Observation ports and claim boundary

The last-prompt Layer-12 state is the only **pre-generation** observation port.
The frozen scalar `v_nat` projection and the paired `k=4-k=0` state change are
mechanism diagnostics. Layer-12 states over generated tokens 1–8 are an
**early-online** observation port, not pre-generation evidence, even when they
are obtained by teacher-forcing the frozen baseline output.

A finite calibration should first test whether a leakage-free final-prompt
probe separates RUF from persistent observed failure on `k=4` rows beyond
prompt length and hop. It should then ask whether the frozen repair produces a
higher CAG rate for RUF than for persistent failures, and whether a threshold
fixed on the answerable comparison rarely triggers on frozen `U-REF` and
`H-REF` controls. Passing these checks would establish a counterfactually
defined, pre-generation-observable repair target in this consumed cohort. It
would not show that the readout is causal, that `v_nat` is direction-specific,
or that activation-gated repair preserves warranted abstention in fresh
behavior; that requires a later sealed intervention experiment.

## Question-conditioned hidden-answer availability

### Local motivation and corrected target

Cycle 9 establishes two facts that must be kept separate [L8]. First, RUF is
preferentially repairable by the frozen global `-2*v_nat` operator: 24/37 RUF
versus 11/49 POF qids reach CAG. Second, neither the frozen Layer-12
last-prompt probe nor scalar v_nat projection identifies RUF: their AUROCs are
0.5058 and 0.406, and U/H routing false triggers are unacceptable. The next
mechanism question is therefore not whether a generic SER score predicts RUF,
but whether the particular gold bridge/final entity remains available in a
question-conditioned representation when the surface answer fails.

GRACE independently motivates looking at evidence handling: Section 4.2
reports that at least 97% of errors in its MuSiQue/2WikiMHQA traces involve
evidence mishandling [A20]. This is a cross-model, step-level taxonomy result,
not a diagnosis of the local Llama cohort. Its four Grounding categories are
groundedness violation, contradiction, confusion, and evidence neglect; the
paper does not validate a retrieval/bridge/integration three-way decomposition
or imply that evidence was already internally processed correctly.

### Methods landscape

| Method | Paper(s) | Core idea | Strength for H14 | Limitation for H14 |
|---|---|---|---|---|
| Shortcut-controlled latent composition | Yang et al. [A21] | Remove head-answer co-occurrence, frequency, and partial-match shortcuts before assessing latent multi-hop composition. | Directly motivates controls for recently read entity strings and question-independent context memory. | Uses parametric factual relations rather than passage-grounded MuSiQue prompts. |
| Layerwise entity inspection and back-patching | Biran et al. [A22] | Decode bridge entities across layers and patch later representations back to earlier computation. | Shows that bridge and final resolution occur at different depths and that incorrect cases can resolve stages later. | Does not supply a universal layer; its Wikidata-style two-hop queries differ from 3/4-hop evidence contexts. |
| Tuned Lens | Belrose et al. [A23] | Train one affine translator per layer to align intermediate states with the model's final vocabulary distribution. | Reduces intermediate-layer drift/bias relative to raw logit lens and permits cheap, frozen candidate ranking. | It estimates latent next-token predictions, not general concept presence or multi-token sequence probability. |
| Patchscopes | Ghandeharioun et al. [A24] | Patch a source representation into a fixed target prompt/model to elicit or score its encoded content. | More expressive for entity interpretation and supports sequence-level checks when vocabulary projection fails. | Target prompt, patch site, and scoring rule add degrees of freedom and must be frozen before target outcomes. |

An exact-model public Tuned Lens now exists [A25], but its empty model card
does not expose training data, optimization, or validation. It can reduce
implementation risk and provide an external-control trajectory after hash and
unembedding compatibility checks. It should not replace a one-run,
generic-corpus primary lens whose data, objective, precision, and checkpoint
selection are locally frozen before target scoring.

### Design synthesis and failure boundaries

1. A six-layer scan cannot be compared with `1/n_cand` or followed by an
   uncorrected best-layer report. Predeclare the layer family and use a joint
   max-statistic/simultaneous-confidence procedure; logit lens may diagnose the
   pipeline but may not choose the reported layer.
2. A genuinely question-conditioned null keeps each context and candidate pool
   fixed while replacing only the question with a length/hop-matched deranged
   question. This requires additional deterministic forwards; relabeling
   candidates on the original state controls chance but does not test question
   conditioning.
3. The primary tuned-lens endpoint must be restricted to uniformly tokenized
   single-token candidate surfaces. Multi-token entities require a frozen
   sequence-scoring Patchscope or another autoregressive readout and cannot be
   approximated by summing ranks from one residual vector.
4. Candidate eligibility and NER/type errors can differ between RUF and POF.
   Freeze construction before state scoring, report attrition by all four
   Cycle 9 cells, and fail as infeasible rather than interpret a severely
   depleted single-token cohort as an H14 rejection.
5. RUF and POF differ in demonstrated `k=0` ability by definition. A higher
   RUF hidden score is an association compatible with withholding, but it can
   also reflect intrinsic item difficulty or lexical composition. The paired
   RUF `k=0` to `k=4` retention diagnostic helps characterize this confound but
   does not eliminate it.
6. A positive decodability result is readout evidence, not causal mediation.
   Showing that `-v_nat` acts through that information would require a later
   activation-patching/ablation experiment on a separately approved design.

## Size-matched legacy judge replication

### Local motivation

Cycle 9 found that the exact frozen binary rubric was not robust across the
original Qwen2.5-14B judge and Mistral-7B: Qwen labeled the 200 natural outputs
65 LAZY/135 DILIGENT, while Mistral labeled them 4/196, with raw agreement
0.685 and Cohen's kappa 0.0512. This establishes judge dependence but does not
identify whether model scale, model family, alignment, or rubric interpretation
caused it.

### Model artifact and design implication

| Candidate | Source | Relevant property | Limitation |
|---|---|---|---|
| `microsoft/phi-4` | Microsoft model card at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` [A26] | Nominal 14B dense chat model from a different family than Qwen and Mistral; permits an approximately size-matched third-judge audit. | The artifact has no validation for this project's behavioral rubric, and replacing Mistral-7B with Phi-4 changes both scale and model family. |

The clean internal audit keeps the original 200 outputs, Qwen reference labels,
legacy rubric, decoding, blinding, and agreement thresholds fixed; only the
independent judge changes. The prior Mistral artifact remains immutable. A
Phi-4 pass would show that at least one different-family 14B judge reproduces
the Qwen boundary; it would be consistent with, but would not causally isolate,
a scale explanation. A failure would show that matching nominal parameter
scale is insufficient. No indexed source directly answers this project-specific
cross-judge replication question.

### Post-plan evidence review: paper precedent versus judge fitness

The Phi-4 technical report [A27] supports calling Phi-4 a strong public 14B
general-reasoning model: it reports better results than Qwen2.5-14B-Instruct on
9 of 12 benchmarks, including GPQA and MATH. That evidence is first-party and
does not include HotpotQA or MuSiQue. More importantly for a deterministic JSON
judge, Phi-4 trails Qwen2.5-14B on DROP and IFEval, and Microsoft explicitly
identifies strict instruction following as a real weakness. Phi-4 is therefore
credible, but not directly validated for this judging role.

The closest multi-hop precedents separate into three roles:

| Role in the paper | Paper and models | Implication for Track 10J |
|---|---|---|
| Multi-hop subject model | SOCRATES [A21] evaluates Mistral Nemo 12B, Mistral Small 22B, Mistral Large 123B, Qwen2.5 7/14/32/72B, and many other families; ICLR 2025 [A28] evaluates Mistral-Nemo-12B and Gemma-2-9B on HotpotQA/2Wiki/Bamboogle. | These papers establish task use, not judge reliability. SOCRATES also finds that within-family scaling improves latent composability only marginally, so parameter count alone is not a sufficient explanation. |
| Multi-hop trace generator/source | GRACE [A20] includes Ministral-3-14B, Qwen 7--35B, Llama-3.1-8B, and Gemma-4-31B on MuSiQue/2WikiMHQA and logical datasets. | Ministral-3-14B is an exact public 14B paper-used candidate [A30], but its generated traces have a 42.6% unfaithful-step rate. This is a caution, not a judge endorsement. |
| Multi-hop evaluator/judge | PathFinder [A29] uses Qwen2.5-72B-Instruct as its LLM judge and trace generator for 2WikiMultiHopQA, MuSiQue, HotpotQA, and WebQuestions. GRACE evaluates detector quality and reports Gemma-4-31B at 77.46 average step F1 versus Qwen3-14B at 56.60. | The closest role-matched evidence favors a substantially larger judge. Qwen2.5-72B is not family-independent from the primary judge; Gemma-4-31B is independent but not size-matched. |

This evidence changes the preferred model according to the scientific question:

1. If the primary goal is a **credible independent robustness audit**, prefer
   `google/gemma-4-31B-it` [A33], subject to a separate hardware/load check. It
   is different-family and has the strongest directly relevant open-weight
   detector evidence, although it changes scale and cannot isolate a 14B effect.
2. If **exactly 14B** is a hard design constraint, prefer
   `mistralai/Ministral-3-14B-Instruct-2512-BF16` [A30] over Phi-4 because it is
   public, Apache-2.0, and explicitly included in a recent multi-hop
   faithfulness study. The claim must remain a size-matched replication, not a
   high-confidence judge validation; its GRACE trace result is weak.
3. If the goal is to test whether the failed Mistral-7B result was mainly a
   **within-family capacity effect**, Mistral-Nemo-12B [A31] or Mistral Small
   22B [A32] is more interpretable than Phi-4 because the family is held closer
   to fixed. Nemo is Apache-2.0 but only 12B; Small is 22B, requires about 44 GB
   in BF16, and uses the Mistral Research License.

No paper validates any of these models on the exact LAZY/DILIGENT rubric. A
model swap still requires a prospective plan revision, a new pinned revision
and pre-run prediction, and the same blind sealing and no-model-shopping rules.

### Gemma-4-31B resource feasibility for Track 10J

The exact official revision now selected prospectively for Track 10J is
`842da3794eaa0b77d5f08bae87a17459d91ff475` [A34]. Its weight index reports
32,682,372,656 parameters and 62,546,177,752 bytes (58.25 GiB) of BF16 weights.
The official vLLM guide sizes the 31B BF16 model at one 80 GB NVIDIA GPU and
documents multi-GPU execution [A35]. It does not establish that four older
24 GB cards without NVLink will load or meet a useful throughput target.

An outcome-blind local snapshot on 2026-08-31 found eight Quadro RTX 6000 GPUs
(23,040 MiB each, compute capability 7.5). GPU 0 was occupied by an unrelated
21,824 MiB vLLM process; GPUs 1--7 each had 22,498 MiB free. GPUs 4--7 form the
preferred same-NUMA four-card set, although communication is PCIe (`PIX`/`NODE`)
rather than NVLink. Four such cards provide 87.88 GiB currently free, whereas
three provide only 65.91 GiB, leaving 7.66 GiB above the weight bytes for all
runtime state and KV cache. Three cards are therefore rejected prospectively;
four cards pass the static capacity calculation.

Host memory and storage are not limiting: 336 GiB RAM was available, the
research filesystem had 9.1 TiB free, and the model was not already cached.
Software is not turnkey. The project environment has PyTorch 2.4.1+cu121,
Transformers 4.49.0, Accelerate 1.13.0, and neither vLLM nor SGLang; Gemma 4
requires Transformers 5.5 or newer. The host driver is 560.35.05 and reports
CUDA 12.5, while current prebuilt vLLM guidance targets newer CUDA binaries.
The least invasive route is therefore a separate, hash-locked Transformers
5.9.0 environment using the already compatible CUDA 12.1 PyTorch line [A36].
The model remains BF16 and unquantized. PyTorch reports BF16 dtype support on
the local GPU, but compute capability 7.5 is not evidence of native Ampere-class
BF16 throughput. Consequently the planning conclusion is
`STATIC_CAPACITY_PASS_LOAD_PENDING`: exactly four GPUs are sufficient on paper,
but execution must first pass a frozen no-offload load/peak-memory/throughput
gate before any of the 200 blind items are opened.
