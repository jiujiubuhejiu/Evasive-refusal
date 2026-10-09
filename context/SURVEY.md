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

## SER/RUF and evidence-routing foundations

*Updated 2026-09-11 from the seven primary papers indexed as A10, A14, A22,
A37--A40.*

### Overview

These seven papers form three distinct lines of precedent. Arditi et al. and
OR-Bench establish that refusal and unwarranted refusal are causally
controllable and behaviorally important, but remain safety-domain precedents
for SER rather than evidence for a reasoning-load mechanism. Lost in the
Middle and GSM-DC establish that extra or badly positioned context can impair
use of available information. Yang et al. (ACL 2024), Hopping Too Late, and
Zhang et al. (ACL 2026) most directly motivate separating evidence recall or
recognition from downstream utilization and testing an oracle repair before
learning a transferable intervention.

### Methods landscape

| Method | Paper(s) | Core idea | Strength | Limitation for SER/RUF | Best result |
|---|---|---|---|---|---|
| Residual refusal direction | Arditi et al. [A10] | Select a per-model harmful-minus-harmless residual direction, then add or directionally ablate it. | Strong causal necessity/sufficiency-style intervention over 13 chat models. | Safety-triggered refusal is not answerable multi-hop failure; the direction is heuristically selected separately for each model and its semantics are unresolved. | One direction per model suppresses harmful refusal or induces harmless refusal across models up to 72B; general benchmark changes are usually small, but TruthfulQA consistently declines after orthogonalization. |
| Large-scale over-refusal benchmark | Cui et al. [A14] | Rewrite toxic seeds into benign borderline prompts, ensemble-moderate them, and retain hard safe prompts plus toxic controls. | Establishes unwarranted refusal as a large, measurable safety--helpfulness problem and provides preservation controls. | No hidden-state or reasoning-load mechanism; generated prompts and LLM moderation introduce benchmark-specific bias. | 80K safe prompts, about 1K hard prompts, 600 toxic controls, 32 models from 8 families; safe- and toxic-prompt rejection rates have Spearman rho = 0.89. |
| Controlled context position/load | Liu et al. [A37] | Hold the question and relevant document fixed while varying document count and relevant-document position. | Cleanly demonstrates that information presence and nominal context capacity do not ensure stable use. | Mainly one-hop NaturalQuestions retrieval and synthetic key-value lookup; no bridge/path mechanism or within-item recoverability phenotype. | U-shaped position curves; GPT-3.5-Turbo can fall below its 56.1% closed-book accuracy when the answer document is in the middle. |
| Bridge recall versus utilization | Yang et al. [A38] | Decode bridge recall with ENTREC, then patch the state along the ENTREC gradient and test one-hop/two-hop distribution consistency. | Explicitly factorizes first-hop recall from causal influence on the second hop. | Parametric Wikidata completion rather than passage-grounded QA; first-token logit lens and single-layer local gradient are approximate. | Across 45,595 prompt pairs, first-hop evidence appears in about 70% of comparisons, second-hop consistency rises in about 60%, and both coincide in about 40%; some relation types exceed 80%. |
| Layerwise localization and back-patching | Biran et al. [A22] | Use Patchscopes to locate bridge/final entity resolution, then patch a later-layer state back to an earlier layer of the same prompt. | Direct precedent for a capability-present-but-computation-too-late failure and oracle repair. | The reported repair rate maximizes over source/target layer pairs per item; it is an oracle ceiling, not a fixed deployable patch, and uses Wikidata-style two-hop prompts. | An oracle source/target pair repairs 32--66% of previously incorrect cases; for LLaMA-3 8B the rates are 38.81% at the first-hop token and 47.16% at the final token. |
| Symbolically controlled distractors | Minglai Yang et al. [A39] | Fix a DAG gold path and inject off-path nodes/edges, separately scoring path selection and arithmetic execution. | Strong control over semantic distractor intensity and process-level error location. | Templated arithmetic rather than natural MuSiQue evidence chains; all training comparisons use LLaMA-3.2-1B. | Hard-distractor training is the strongest tested regime; PRM-guided search improves OOD step accuracy by up to 6.29 points. |
| Oracle document-recognition instruction | Zhang et al. [A40] | In an 18-document factorial design, name the two gold document indices with MFAI and compare matched, unmatched, and no-instruction conditions. | Closest direct precedent: includes MuSiQue and Llama-3.1-8B and links behavioral rescue to increased attention on gold documents. | MFAI exposes gold locations and reduces the search space, so the authors call it an upper bound on recognition failure; it is prompt-level and does not intervene on an internal causal path. | Matched MFAI raises low-visibility MuSiQue accuracy by 4.83--11.49 points; Llama-3.1-8B falls from 40.45% gold-only to 23.28% average full-context accuracy. |

### Key findings

- A low-dimensional causal direction can control a high-level refusal behavior
  [A10], but this is an existence proof in the safety domain, not evidence that
  RUF has a single shared direction. Its harmless-refusal induction and
  TruthfulQA degradation make preservation a mandatory endpoint.
- Across context retrieval, latent factual composition, and controlled
  distractor studies, `information present` is repeatedly weaker than
  `information used` [A37--A39]. Yang et al. [A38] supplies the clearest formal
  recall/utilization split, while Biran et al. [A22] shows that rerunning a
  representation through earlier computation can repair some failures.
- Zhang et al. [A40] is the closest subject-model/task precedent: it includes
  MuSiQue and Llama-3.1-8B, and an oracle evidence-location cue both shifts
  attention and improves accuracy. However, its own diagnostic-scope statement
  prevents treating the gain as a precise estimate of pure recognition: naming
  two gold documents also shrinks the search space and can ease synthesis.
- None of the seven papers defines an observed same-item potential-outcome
  stratum like `CAG(k0)=1, CAG(k4)=0`, measures the causal contribution of an
  unchanged support prefix to post-question computation, and then requires
  RUF-over-POF rescue plus ROBUST-CAG preservation. That joint test remains the
  project-specific contribution.

### What works

- Hold task content fixed and manipulate only context position or distractor
  structure [A37, A39, A40].
- Separate recall/recognition from downstream use with an intervention, rather
  than infer mechanism from final accuracy alone [A38, A22].
- Use oracle interventions to establish repairability before attempting a
  shared or deployable policy [A22, A40].
- Evaluate a desired behavioral change together with controls on benign,
  toxic, or already-correct behavior [A10, A14].

### What does not establish the target mechanism

- A harmful-versus-harmless mean direction does not establish a generic RUF
  direction [A10].
- A U-shaped accuracy curve or distractor-induced decline does not distinguish
  evidence recognition, routing, synthesis, and arithmetic execution without
  additional interventions [A37, A39].
- Raw attention redistribution is not by itself causal mediation. Zhang et
  al.'s behavioral MFAI intervention is informative, but its attention analysis
  is performed on 100 priority-sampled successful/rescued examples [A40].
- Maximizing repair over a layer-pair grid is an oracle potential estimate, not
  held-out efficacy or preservation of one frozen intervention [A22].
- A bridge readout based on the first entity token does not establish that a
  complete multi-token entity or passage-grounded chain is available [A38].

### Open gap and implication for the RUF experiment

The missing experiment starts from an observed within-item capability--
performance gap, verifies that the support prefix and its source states are
unchanged, and measures whether real distractors reduce the causal
gold-support-to-question/answer contribution relative to `k0` and
length-matched neutral filler. A routing-only oracle restoration must then beat
matched-distractor and sham paths on RUF, outperform the same repair on POF,
and preserve ROBUST-CAG. Only after this fixed-path conjunction succeeds is it
scientifically justified to learn a cross-item routing direction. This design
combines the controlled-load logic of [A37, A39], the recall/use distinction of
[A38], the oracle-repair logic of [A22, A40], and the selectivity warning of
[A10, A14].

### Per-paper notes

#### Refusal in Language Models Is Mediated by a Single Direction (Arditi et al., 2024) [A10]

- **Methodology:** Harmful and harmless instruction sets contain 128 training
  and 32 validation examples each. Difference-in-means candidates span layer
  and post-instruction position; a validation procedure selects one candidate
  per model. Addition is performed at one selected layer over all positions,
  while directional ablation removes the component at all layers and positions.
- **Key result:** One per-model direction controls refusal across 13 open chat
  models from 1.8B to 72B. Rank-one orthogonalization usually leaves MMLU, ARC,
  and GSM8K close to baseline, but TruthfulQA consistently falls.
- **Strength:** Demonstrates a bidirectional causal intervention rather than a
  passive representational correlation.
- **Limitation:** The direction is heuristically selected and may encode harm or
  danger rather than refusal itself; safety refusal is distributionally and
  functionally different from RUF.
- **Relevance:** Direct mechanistic precedent for SER and a warning that a
  generic behavioral axis requires strong off-target preservation tests.

#### OR-Bench: An Over-Refusal Benchmark for Large Language Models (Cui et al., 2025) [A14]

- **Methodology:** Mixtral rewrites toxic seeds into benign borderline prompts;
  GPT-4-Turbo, Llama-3-70B, and Gemini-1.5-Pro ensemble moderation filters them.
  Hard-1K is sampled from safe prompts rejected by at least three strong model
  families, with toxic controls retained.
- **Key result:** The benchmark contains 80K safe prompts over ten categories,
  about 1K hard prompts, and 600 toxic controls. Across 32 models in eight
  families, safe and toxic rejection correlate at Spearman rho = 0.89.
- **Strength:** Makes the helpfulness--safety preservation trade-off measurable
  at scale.
- **Limitation:** It is a safety-boundary benchmark built with model-generated
  and model-moderated data, not a reasoning mechanism study.
- **Relevance:** Supports SER's importance and the need to retain U/H or toxic
  controls whenever a learned intervention might alter refusal broadly.

#### Lost in the Middle: How Language Models Use Long Contexts (Liu et al., 2024) [A37]

- **Methodology:** For 2,655 NaturalQuestions queries, one answer-containing
  paragraph and `k-1` retrieved distractors are reordered across 10, 20, or 30
  document contexts; a synthetic key-value task isolates retrieval.
- **Key result:** Most tested decoder-only models show primacy/recency effects
  and a middle-position trough. Adding retrieved documents beyond 20 gives only
  about 1--1.5 points of reader improvement despite rising retriever recall.
- **Strength:** Provides a clean same-question context-position manipulation.
- **Limitation:** It does not distinguish internal recognition from synthesis
  and is not a multi-hop bridge-routing experiment.
- **Relevance:** Establishes the macro premise that included evidence and a long
  context window do not imply reliable evidence use.

#### Do Large Language Models Latently Perform Multi-Hop Reasoning? (Sohee Yang et al., 2024) [A38]

- **Methodology:** TWOHOPFACT contains 45,595 Wikidata-derived prompt pairs over
  52 relation compositions. ENTREC projects the hidden state at the last token
  of the bridge description through the unembedding and scores the first bridge
  token. A gradient-aligned activation patch increases ENTREC; symmetric
  cross-entropy between one-hop and two-hop output distributions measures
  downstream consistency.
- **Key result:** Aggregate first-hop recall evidence is about 70%, a recall
  increase improves second-hop consistency about 60% of the time, and both
  effects coincide about 40% of the time versus a 25% random reference. Strong
  above-80% pathways occur only for subsets of relation types; recall scales
  with model size but utilization does not clearly scale.
- **Strength:** Directly operationalizes `knowing the bridge` separately from
  `using the bridge` and adds an intervention between the two.
- **Limitation:** The logit-lens readout uses only the first entity token, the
  intervention is local to one layer, and the task uses parametric facts rather
  than supplied MuSiQue passages.
- **Relevance:** The clearest conceptual antecedent for availability versus
  utilization, but not direct evidence that the local RUF cohort has this gap.

#### Hopping Too Late (Biran et al., 2024) [A22]

- **Methodology:** The authors construct 82,020 Wikidata two-hop queries, filter
  shortcuts, and retain failure cases where both component hops are answered
  correctly in isolation. Patchscopes locates bridge and final entities;
  back-patching writes a later-layer state into an earlier layer at the same
  token and continues greedy decoding.
- **Key result:** Bridge entities usually resolve in early layers and final
  entities later; incorrect cases often resolve stages later. Searching all
  source/target layer pairs finds a rescuing patch for 32--66% of failures.
- **Strength:** Closely matches the idea that the required capacity exists but
  computation is completed too late to be used downstream.
- **Limitation:** The rescue statistic is an item-wise oracle over layer pairs;
  the method is explicitly not yet a practical fixed inference procedure.
- **Relevance:** Supports an oracle-repair phase, but also requires us to freeze
  layer/position independently before claiming held-out causal repair.

#### How Is LLM Reasoning Distracted by Irrelevant Context? (Minglai Yang et al., 2025) [A39]

- **Methodology:** GSM-DC builds a symbolic dependency DAG, freezes one gold
  solution path, injects controllable off-path nodes/edges, and separately
  evaluates path accuracy and arithmetic execution. It also tests clean versus
  distractor continued pretraining and PRM-guided tree search.
- **Key result:** More distractors degrade accuracy with a depth-dependent
  power-law trend and harm both path choice and arithmetic. Hard-IC training is
  strongest among tested regimes; PRM search adds up to 6.29 OOD step-accuracy
  points.
- **Strength:** Provides unusually precise control over distractor intensity and
  gold reasoning structure.
- **Limitation:** Natural-language realization remains templated, and all
  training interventions are evaluated only on LLaMA-3.2-1B.
- **Relevance:** Direct manipulation precedent for `k0 -> k4`, while RUF adds
  the stricter same-item demonstrated-capability phenotype and natural MuSiQue
  evidence.

#### Failure Modes in Multi-Hop QA (Zhang et al., 2026) [A40]

- **Methodology:** The core factorial design uses 18 documents in three
  positional buckets, two gold documents, 1,246 two-hop MuSiQue and 402 NeoQA
  items, and five model configurations including Llama-3.1-8B. Matched MFAI
  explicitly names both gold document indices; unmatched MFAI points to
  mirrored non-gold locations.
- **Key result:** Performance is governed more by absolute evidence bucket than
  within-bucket distance, producing a weakest-link pattern. Matched MFAI raises
  low-visibility MuSiQue accuracy by 4.83--11.49 points and shifts attention
  toward gold documents; full context reduces Llama-3.1-8B MuSiQue accuracy
  from 40.45% gold-only to 23.28% on average.
- **Strength:** The closest external precedent in dataset, model, distractor
  setting, and oracle evidence-routing rescue.
- **Limitation:** Gold indices are given in the prompt, reducing an 18-document
  search to two documents and potentially easing synthesis. The paper therefore
  calls MFAI an upper-bound diagnostic, reports no log-probability/path-level
  mechanistic intervention, and fixes rather than semantically matches
  distractor order.
- **Relevance:** Strongly motivates official-gold-span oracle controls, but
  leaves the exact RUF question open: whether real load reduces an unchanged
  support pathway's causal contribution and whether internal routing-only
  restoration preferentially rescues the observed RUF stratum.

## Primary-source interpretation audit (2026-09-15)

This recheck supplements the existing per-paper entries; it does not introduce
a new experiment or replace their task/model limitations.

**A40: recognition evidence and selection.** The final
[ACL paper](https://aclanthology.org/2026.acl-long.1937.pdf), Section 3.1,
explicitly treats gold-index MFAI as an oracle that also eases search/synthesis.
Appendix A.4 prioritizes MFAI-correct/baseline-incorrect examples, fills with
both-correct examples, and excludes MFAI-incorrect/baseline-correct examples.
Its attention plots are therefore conditional diagnostics, not an unbiased
failure-versus-success mediation estimate. The weakest-link interpretation also
concerns the least accessible required evidence; a sum over all gold documents
can conceal a deficient individual link. The latter is a measurement implication,
not a new empirical result. No numerical revision to the indexed paper results
is needed.

**Complementary causal questions.** [A38](https://aclanthology.org/2024.acl-long.550/)
separates bridge recall from downstream use. [A22](https://aclanthology.org/2024.emnlp-main.781/)
examines delayed computation with back-patching; its searched rescuing layer
pairs are explicitly not a fixed practical inference method. These motivate
separate availability, timing and utilization measurements rather than treating
a successful intervention as proof of all three.

**Construction and load controls.** [A10](https://arxiv.org/html/2406.11717v3)
uses a mean activation difference and both addition and directional removal,
providing precedent for distinguishing control from a stronger mediation claim.
[A37](https://aclanthology.org/2024.tacl-1.9/) motivates position controls;
[A39](https://aclanthology.org/2025.emnlp-main.674/) holds a solution path fixed
while varying distracting context and separates path from execution accuracy.
Neither external result determines the mechanism of a new paired-failure cohort.

**Causal-design distinction, rechecked for Cycle 17 planning.**
[A8](https://arxiv.org/abs/2303.02536) uses intervention-based alignment of
high-level variables and distributed representations. This motivates testing
counterfactual representation values rather than inferring mediation from a
cosine. [A10](https://arxiv.org/html/2406.11717v3) supplies direction-control
precedent, while [A38](https://aclanthology.org/2024.acl-long.550/) separates
recall from utilization. Bidirectional additive control, naturally occurring
coordinate transfer and content-use mediation therefore need separate tests.
The specific staged experimental proposal is recorded only in RSD.md.

## Decomposition: established benefit and mechanistic boundary (2026-09-16)

Decomposed Prompting [A41] already evaluates modular subtask prompting on
long-context and open-domain multi-hop QA. Madhwal et al. [A42], in its July
2026 v2, studies Direct/Assistive/Incremental regimes for closed-book QA and
uses disagreement as a reliability signal. These are relevant precedents for
behavioral component checks, not evidence about an internal mediator under
matched distractor load. Together with A40's explicit oracle caveat, they limit
the novelty of merely showing that decomposition or supplied bridge information
improves answers. A22/A38 motivate the stronger, separate question of when
intermediate information forms and whether it causally affects downstream
computation. Project-specific comparisons and recommendations remain in RSD.md.

## Dataset interfaces for component questions (2026-09-16)

The official MuSiQue repository [A43] and pinned local official-format files
provide component questions, intermediate answers and supporting paragraph
indices. References such as #1 address decomposition list positions; the
per-component id is an upstream dataset identifier. This distinction matters
for correct dependency substitution and branching compositions.

2WikiMultiHopQA [A44] documents evidence triples, supporting sentences and
entity metadata. Those annotations can support an evidence-graph adapter, but
do not automatically supply validated natural-language component questions.
Neither dataset's annotations replace semantic evidence-sufficiency checking.

## Distractor robustness, underthinking and activation adaptation (2026-09-16)

### Methods landscape

| Method / paper | Core idea | Strength | Limitation |
|---|---|---|---|
| GSM-IC / [Shi et al., A45](https://proceedings.mlr.press/v202/shi23a/shi23a.pdf) | Add irrelevant content to an unchanged arithmetic problem. | Direct paired robustness test, including originally solved items. | Behavioral failures do not identify their internal cause. |
| GSM-DC / [Yang et al., A39](https://aclanthology.org/2025.emnlp-main.674.pdf) | Fixed gold DAG; separate path, arithmetic-step and final-answer scores. | Distinguishes path selection from execution errors. | Templated arithmetic; visible solution metrics are not neural mediation measurements. |
| Underthinking / [Wang et al., A46](https://papers.nips.cc/paper_files/paper/2025/file/2bfc4acb2e5c4af1576d14b0df9a664c-Paper-Conference.pdf) | Diagnose thought switching and penalize transition tokens during decoding. | Includes an intervention, beyond trace correlations. | Long-reasoning-model setting; does not manipulate distractor load or a residual direction. |
| CLADA / [A47](https://aclanthology.org/2026.findings-eacl.270.pdf) | Use surprisal/entropy in adaptive activation masks. | Connects input statistics to an efficiency intervention. | Activation similarity, sparsity and useful reasoning are different quantities. |

### Findings and interpretation limits

- **A45, introduction:** At most 18% of originally solvable problems remain
  correct across *all* tested irrelevant-information variants. This is an
  across-variants robustness statistic, not an 82% failure rate for a single
  distractor. Mitigations include irrelevant-context exemplars and instructions.
- **A39, Sections 3.4 and 4.3:** Errors can occur even with the right reasoning
  path, and final-answer scores can conceal invalid intermediate computation.
  This supports distinguishing component execution from composition, rather
  than presuming that every failure is a retrieval or disengagement problem.
- **A46, Sections 2.2 and 3:** Promising-thought labels use model assessment;
  TIP changes output logits. Neither directly establishes an internal
  representation of unused information. Longer unsuccessful traces caution
  against treating token count as effective reasoning depth.
- **A47, Section 2.2:** Authors interpret natural-language activation-pattern
  changes as recruitment of emergent neurons at high surprisal/entropy.
  Consequently this is not evidence for a universal load-to-deactivation law;
  the paper's load proxies also differ from added irrelevant documents.

**Synthesis:** These sources support the importance of disrupted reasoning
under distraction and leave multiple causes open: evidence access, path
selection, local execution, persistence and composition. They do not establish
SER, RUF-specific representations, or a signed recovery mechanism. A45/A39 are
central antecedents; A46 supplies a useful alternative mechanism; A47 supplies
peripheral background. Project-specific novelty and outcome boundaries are
recorded in the appended Cycle 19 literature audit in RSD.md.

## Mixed-failure steering: resources and nearest methods (2026-09-25)

Questions with verifiable answers, annotations on generated traces, and
activation interventions are three different resources. An error label on a
saved trace does not automatically describe another model answering the same
question. Project-specific recommendations are recorded in RSD.md.

### Methods landscape

| Resource / method | Available evidence | Strength | Limitation |
|---|---|---|---|
| GRACE [A20, A48] | Four grounding and four inference error categories | Direct taxonomy with human evaluation labels | Training labels are LLM consensus; human test traces are selected difficult cases; labels belong to recorded outputs |
| GSM-DC [A39, A49] | Symbolic graph, path, numerical answer and step evaluator | Separates path and arithmetic errors under controlled distraction | Synthetic arithmetic; structured output/parser contract needs checking |
| DeltaBench [A50] | Long traces with correctness, usefulness and reflection annotations | Several domains and detailed error analyses | Long generation cost; intermediate errors may be self-corrected |
| MR-Ben [A51] | Questions, supplied solutions and error analyses | Examples of substantive reasoning mistakes | Native task is evaluating another solution, not generating one's own |
| Weakest Link [A40, A54] | Controlled multi-hop evidence positions and oracle cues | Direct overlap with MuSiQue and Llama-3.1-8B | Recognition/synthesis are intervention-based interpretations, not a universal label taxonomy |
| SEAL [A52] | Thought-category contrasts and thought-boundary steering | Reasoning control and cross-task precedent | Execution versus reflection/transition, not outcome correctness |
| AdaRAS [A53] | Correct/incorrect trajectory contrasts, neuron selection and gating | Closest mean-difference and cross-dataset precedent | Sparse MLP intervention with a trained gate; inspected transfer evaluation does not hold out a named error type |
| SOPHIA [A55] | State-pair vector bank and self-loop controller | Failure-process intervention | More complex dynamic method; only abstract reviewed here |
| SPARK [A56] | Length-adjusted susceptibility and coordinated-layer anchors | Highlights input-length confounds | Different selection signal; only abstract reviewed here |
| Pre-CoT answer steering [A57] | Prediction and intervention before visible reasoning | Early signals can change subsequent answers | Answer changes alone do not establish valid reasoning |

### Artifact checks

GRACE's schema contains original question identity, generator model, full
context, reference/final answers and step annotations. An in-memory inspection
of its public MuSiQue test JSONL confirmed 106 records and multiple generator
families including Llama-3.1-8B-Instruct. This verifies source availability,
not compatibility with our exact prompts, decoding or natural trajectories.
The schema does not supply cached hidden states.

GSM-DC's public API confirms the JSON artifact indexed in A49; its repository
documents generation and evaluation. No evaluator was executed. Weakest Link
documents a roughly 37 MB preprocessed release and separate response links;
these archives were not downloaded. MR-Ben and DeltaBench expose official data
endpoints, but supplied critiques and solutions must be separated from inputs
when studying task solving rather than error detection.

### Closest method comparisons

SEAL [A52, Section 4] constructs execution-minus-reflection/transition thought
directions and intervenes at thought boundaries. AdaRAS [A53, Sections 3–4]
uses mean MLP activations over same-input successful/failed trajectories,
selects neurons and learns a gate. Its ablations report damage from
indiscriminate intervention, and its transfer evaluation applies AIME-derived
features to other mathematics/code datasets. A dense residual vector is a
simpler operator, not the same method.

Correct/incorrect steering and cross-task transfer therefore already have close
priors. A deliberate error-type-held-out evaluation answers a different
question from transfer between datasets. No such experiment was identified in
the inspected SEAL/AdaRAS sections; this is not an exhaustive novelty claim.
SOPHIA, SPARK and pre-CoT steering provide additional process-control and
interpretation precedents, without establishing a universal failure mechanism.

### Implications for scoping

Pool binary failures only after defining a common endpoint, while retaining
original category, generator, source, question identity and annotation level.
An unfaithful step and an incorrect final answer are not interchangeable.
Success controls within each source and matched input conditions help reduce
dataset imbalance. The remaining question is whether a fixed intervention
benefits an error type excluded from fitting and tuning, beyond retry or
generic perturbation. Specific project choices remain prospective in RSD.md.

## Failure repair: overlap, citation edges and remaining questions (2026-09-25)

This audit extends the preceding abstract-level search with primary methods,
appendices and bibliographies. It concerns a separate possible research line;
project decisions and prospective scope are recorded in RSD.md.

### Verified citation relations

SEAL [A52] is cited by Manifold Steering [A58, reference 7], RankGuide [A59,
Sections 2.3/4.2 and Appendix A.2], and SOPHIA [A55, Section 2/Figure 1].
RankGuide explicitly adopts its thought-category contrast and compares against
SEAL. TALAN [A60, Section 2/reference 6] cites AdaRAS [A53] as related work,
but develops a co-trained latent adapter rather than extending its algorithm.
TACT, PRISMS, StepFlow, DynaSteer and the medical failure-regime study [A61-A65]
are relevant adjacent work; an edge to either seed was not found in their
inspected bibliographies. OpenAlex returned zero citation counts for the
arXiv seed records despite the verified references, and Semantic Scholar's
public API was rate-limited. Neither index result establishes an exhaustive
forward-citation list or an absence of later work.

### Methods landscape

| Work | Contrast or intervention | Established overlap | Remaining distinction |
|---|---|---|---|
| SEAL [A52, v3] | Execution vs reflection/transition at thought boundaries | Behavioral direction, reasoning gains, cross-task transfer | Does not contrast named failure outcomes or hold out an error category |
| AdaRAS [A53, v3] | Correct/incorrect trace means, sparse polarity-selected MLP neurons, learned gate | Direct predecessor of binary pooled-failure correction and dataset transfer | Its correctness-risk gate is not an estimate of the benefit of a particular intervention |
| Manifold Steering [A58] | PCA projection of an overthinking direction | Denoising/subspace and cross-domain extensions | PCA projection alone is an established method, not an unexplored extension |
| RankGuide [A59] | Rank-filtered SEAL-like contrast plus small/large-model routing | Selection of calibration examples and multiple behavioral failure analyses | Larger-model routing supplies an additional source of capability |
| SOPHIA [A55, full text] | Per-cluster crosser-minus-stayer directions, self-loop gate | Local state-conditioned intervention | Main endpoint is cluster exit, not proof of final-answer repair |
| TALAN [A60] | Sequence-conditioned latent side path co-trained with an adapter | Input-conditioned activation intervention | Requires supervised post-training and addresses a different engineering objective |
| TACT [A61] | Two failure-vs-calibrated directions, Gram-Schmidt, conditional correction | Failure-specific axes and interference mitigation | Both target behaviors are known during extraction; no inspected strict held-out-type repair study |
| PRISMS [A62] | Sparse failure-specific detection/control, bidirectional tool-call intervention | Typed failure monitoring and selective repair, cross-corpus transfer | Call suppression and elicitation are opposite actions; shared readout/control basis is not a universal failure basis |
| StepFlow [A63] | Shallow attention redistribution and deep step momentum | Correctness repair with post-hoc error analysis | Counts of repaired error types need all baseline errors as denominators to establish selective efficacy |
| DynaSteer [A64] | Clustered contrastive forks, Fisher-LDA, entropy/early-time gating, rollback | Pattern-dependent correctness steering, timing, math/code/QA evaluation | Latent reasoning clusters are not a strict held-out semantic error category |
| Medical failure regimes [A65] | Shared/per-mode contrasts, decomposition, probes, rank-k, gating | Direct precedent for comparing pooled and typed failure directions | Finds null/harm under tested operators; does not establish universal non-correctability |

### Corrections to the initial novelty assessment

The closest obstacle is broader than AdaRAS. A65, Sections 4.2/4.6/5 and
Appendices E/I, already studies both shared and type-specific directions,
shared/specific geometry, and unsuccessful correction. Its three descriptive
groups are overthinking, knowledge deficit and reasoning-chain break; the
last two have weaker annotation agreement. TACT already tests interference
between two failure axes, and DynaSteer already learns cluster-conditioned
directions. Therefore none of pooling, a category breakdown, orthogonalization,
adding rank, adding a gate, or moving to multi-hop QA is sufficient novelty.

AdaRAS v3 Section 3.4 describes same-input, opposite-outcome self-sampling;
Appendix A.1 separately specifies Qwen3-32B as the generator for the preliminary
probe dataset. Do not equate that appendix dataset with all natural outputs of
the intervened model. Section 3.3 and Appendix C.1 train an attention classifier,
so frozen base weights do not mean an entirely untrained pipeline. Its
larger-model evaluation applies the method again; it does not establish direct
reuse of an unaligned vector between model coordinate systems.

SOPHIA's abstract is broader than its inspected endpoint: Section 4 constructs
one leave-cluster direction per cluster rather than conditioning every pool on
both a source and a specified destination. Section 5 measures next-step exit
from held-out incorrect stayer prefixes; its checklist acknowledges pending
end-to-end and transfer results. This establishes a local control precedent,
not a confirmed final-answer recovery result.

### Research opportunity and strength of evidence

A strict error-type-held-out intervention study remains a plausible extension
of the inspected work, but a new split alone would be a limited contribution.
Its stronger question is whether correction learned from some failure types
transfers functionally to another type, and whether that transfer has stable,
explainable boundaries. Different domains can share the same error types, so
existing cross-domain transfer does not answer this question. Conversely,
geometrically aligned failure vectors can be causally ineffective or harmful
[A65], so cosine similarities do not suffice.

A useful causal comparison would hold the intervention operator fixed while
varying which labeled failures determine its direction. Compare per-type,
pooled and target-type-excluded source pools at equal calibration budgets;
evaluate their effects on every predeclared baseline failure category and on
baseline-correct controls. The functional response pattern, rather than label
names alone, could reveal which errors share a useful correction. This is a
hypothesis requiring new evidence, not an observed common failure mechanism.

One possible method extension targets expected intervention benefit rather
than failure risk. A failure-risk detector estimates how likely an unsteered
answer is to be wrong; a benefit predictor would estimate whether the fixed
intervention improves success probability relative to unsteered continuation.
The inspected AdaRAS/PRISMS gates use the former, and DynaSteer uses entropy
and trajectory position. Learning a benefit signal requires paired or
randomized development interventions, budget-matched decoding and sealed
evaluation. Its novelty beyond this inspected set needs a dedicated search
before a method claim, and it is not the minimum initial study.

### Single-layer SER intervention versus reasoning-steering baselines

Primary methods were rechecked for the user's proposed efficacy comparison.
SEAL [A52, v3 Section 4.2] itself adds one fixed vector at a selected layer,
at thought delimiters. Thus single-layer vector addition does not distinguish
the SER operator from all reasoning-steering methods. AdaRAS [A53, v3 Sections
3.1-3.3] adds sparse MLP offsets and learns a failure gate. Its offline neuron
selection/gate training is additional machinery, but the MLP addition itself
is inexpensive. Layer location alone does not establish lower runtime cost.
The current SER intervention operates at all prompt and generated positions;
SEAL's boundary-only intervention has a different frequency.

For a fixed offset before a linear MLP down-projection, the added output is
W_down times that offset. This is a linear-algebra consequence of AdaRAS Eq. 3,
not a claim that its multi-layer selection, gating and temporal policy equal
the current single-layer residual intervention. Sparse internal additions
should not be assumed slower than a dense residual addition without measuring
the implementations and generated sequence lengths.

A matched-operator correctness-contrast baseline can isolate direction
construction from intervention placement. A separate faithful AdaRAS/SEAL
comparison addresses end-to-end utility. Those are different comparisons:
restricting every method to the SER hook would no longer evaluate the native
AdaRAS algorithm. Same dataset alone is insufficient; subject weights,
evaluation questions, decoding budget and scoring must be aligned, with
method-specific development tuning and calibration costs reported. SEAL also
requires a meaningful population of reflection/transition thoughts; failure
to instantiate that contrast in short-answer outputs is not evidence that its
original reasoning setting has been beaten.

### Quantitative verification of SEAL and AdaRAS (2026-09-26)

| Method | Empirical strength | Qualification for comparison |
|---|---|---|
| [SEAL, A52 v3](https://arxiv.org/html/2504.07986v3) | Tables 1–2 evaluate three subject sizes and transfer a MATH-derived direction to GSM8K and code. | Gains depend on model and task; QwQ MATH-Hard declines. Main Table 2 and ablation Table 4 disagree on the 7B GSM8K score (88.4 versus 88.9). Use Table 2 for the main comparison. |
| [AdaRAS, A53 v3](https://arxiv.org/html/2601.19847v3) | Tables 2–4 include correctness steering, cross-task transfer and a larger subject; Appendix E adds stronger controls and models. | Main AIME denominators are only 23 and 22. Probing exceeds AdaRAS on AMC-12. Post-training baselines are different checkpoints, while CoT and Probing provide within-subject comparisons. |

The exact model/baseline/result audit is recorded in the appended RSD
Knowledge Sources entry. All reported differences are absolute accuracy
percentage points. Main greedy accuracy and appendix maj@4/pass@4 remain
separate metrics; the current SER matched-operator comparison remains a
supervision comparison rather than a faithful implementation of either paper.

### Selecting an initial shared AdaRAS evaluation (2026-09-26)

For comparison in AdaRAS's reported model/task setting, Qwen3-1.7B plus
MATH-500 is a reasonable initial candidate [A53, A67]: 500 fixed evaluation
questions, mathematical answer checking and a published within-model control.
The scientific feasibility of a SER-derived direction remains unestablished:
natural SER must be observed in disjoint construction data without redefining
ordinary errors or token-limit truncation as SER. The existing Llama vector
cannot be transplanted numerically into Qwen's representation space.

If reusing the exact existing vector is the priority, retain
Llama-3.1-8B-Instruct. Evaluation on MATH-500 then tests transfer from the
original multi-hop construction distribution; AdaRAS must be reconstructed
on that same subject model, and calibration-domain/budget differences must be
explicit. A matched-supervision comparison requires shared construction
questions, while a comparison of native methods retains AdaRAS's sparse MLP
interventions and learned gate. Fix prompts, model/mode, evaluation IDs,
generation budget, answer checker and development tuning opportunities.

Qwen's recommended sampling protocol [A66] differs from AdaRAS's main greedy
protocol [A53]; choose and report the intended protocol before evaluation.
The inspected repository has AIME quickstart configurations, not a ready-made
MATH recipe. This entry supports scope discussion only; no new run is started.

### Using reported AdaRAS results (2026-09-26 clarification)

A literature-score comparison does not require rebuilding AdaRAS. For
Qwen3-1.7B/MATH-500, report both 86.40 (in-domain RCNs, A53 Table 2) and
87.40 (AIME-derived RCNs, Table 3), alongside the paper baseline 84.80.
Mark these as reported results and separately measure our own unsteered
baseline and SER intervention under a documented common evaluation protocol.
A similar baseline score is a useful check, not proof that protocols match.
Our intervention gain uses our measured baseline, not the paper's baseline.
Aggregate literature scores alone neither isolate the supervision signal
nor supply per-question outcomes for a paired SER-versus-AdaRAS test.

### SER-first evaluation order (2026-09-26)

The human prefers evaluating SER steering before a local test-set baseline.
That order is compatible with a reported-score screen. Unsteered generations
on disjoint construction questions remain necessary to identify natural SER;
they are not a measured unsteered MATH-500 comparator. The reported 84.80 accuracy
cannot be entered as the outcome of our unrun control. No theory guarantees
that separate deployments share the same score.

The inspected AdaRAS grader extracts the last boxed final answer and applies
its own normalization/numeric comparison rather than a general symbolic
solver. Its prompt/thinking/parser choices should be pinned together when
using the paper as an external reference [A53]. MATH training subsets [A68]
provide a disjoint construction candidate; natural SER support remains a
feasibility condition and cannot be obtained by relabeling mathematical errors.

## Tools for paired response and reasoning-process analysis (2026-10-02)

The human asks for existing tools and papers for explaining before/after SER response changes. This is a literature/resource audit, not an experiment proposal or execution. Sources A69-A71 supplement existing A20/A43/A48/A50. Earlier context remains unchanged.

| Method / source | Core idea | Strength for our question | Limitation | Verified artifact or evaluation scope |
|---|---|---|---|---|
| [GRACE, A20/A48](https://github.com/pvhoang14/GRACE-benchmark) | Annotate evidence faithfulness and error type per step | Direct MuSiQue task match; evidence neglect and entity/relation confusion are useful repair descriptors | Benchmark/schema, with no standalone evaluator found in the inspected tree; faithful statements need not advance the question | Human test set: 437 traces / 2,044 steps across four tasks; training labels are LLM consensus |
| [ReCEval, A69](https://arxiv.org/html/2304.10703v2) | Separate correctness from informativeness | Direct framework for distinguishing valid progress from repetition | Information gain targets the generated answer; high gain toward a wrong answer is not gold-verified progress. Code is labelled preliminary | Meta-evaluation on Entailment Bank, GSM8K and DROP; evaluation and PVI-training code published |
| [ROSCOE, A70](https://github.com/facebookresearch/ParlAI/tree/main/projects/roscoe) | Score semantic, logical and linguistic properties automatically | Published custom-data interface suitable for auxiliary before/after scoring | Embedding/NLI proxies need task-specific validation; cannot certify completed dependency links | Paper evaluates five human-annotated and six programmatically perturbed diagnostic datasets |
| [DeltaBench, A50](https://aclanthology.org/2025.acl-long.905/) | Evaluate long traces and error-detecting critics | Useful annotation dimensions: first error, usefulness, strategy shifts and reflection | Long mathematics/code/general traces differ from our short context-grounded responses | 1,236 traces; repository exposes dataset links, critic prompt and evaluation entrypoint |
| [Overthinking, A71](https://github.com/galaxyChen/overthinking) | Measure correctness and diversity contributed by successive solutions | Public splitting, solution scoring, clustering and token-efficiency code | Process efficiency intentionally excludes correctness and is degenerate at 100% for a single solution | Paper Table 1 reports both accuracy and outcome/process efficiency; code functions inspected |

**Synthesis:** GRACE supplies the closest error labels; ReCEval supplies the correctness-versus-new-information distinction; official MuSiQue decomposition [A43] supplies project-specific intermediate targets and dependency structure. This combination is a recommended adaptation, not a published complete SER evaluation tool. ROSCOE can provide secondary batch diagnostics; DeltaBench contributes first-error and usefulness annotation examples. The efficiency pipeline should be adapted only where responses actually contain multiple solution attempts.

**Measurement boundaries:** Preserve separate scores for valid claims, dependency-supported question progress, redundant text and answer correctness. ReCEval's conditional information gain and the overthinking paper's diversity metric cannot replace gold-grounded progress. Missing explicit steps in concise answers remain unobserved. Four paired outcome groups and the existing correctness-direction arm are project-specific comparison logic, not capabilities automatically supplied by these repositories. No reviewed resource is claimed to measure latent causal computation from response text alone.

**Per-paper borrowing notes:** GRACE's taxonomy supports distinguishing newly used evidence from new hallucinations. ReCEval's Sections 4.1-4.4 explain local/global checks, information gain and minimum-over-steps aggregation; that aggregation need not answer our question about additional completed subgoals. ROSCOE exposes reference-free and reference-based scoring rather than a single universal reasoning score. DeltaBench's README specifies section-level usefulness and first-error annotations, which may inspire a concise evidence-linked rubric. Overthinking's Section 2.3 defines process efficiency as token allocation to distinct solutions, explicitly independent of correctness; applying it unchanged to single-answer traces would be uninformative.

No package was installed, no model called, and no new score was computed on project responses. Runtime compatibility and local judge reliability remain untested. Any implementation will need a separately frozen protocol; this audit does not change Cycle 19 or the completed Track 10M endpoint.

### Feasibility of combining these components (2026-10-02)

The recommended implementation is a task-specific response evaluator informed by A20/A48, A43 and A69, with optional A70 diagnostics. It is not a concatenation or average of the published metric scores. GRACE supplies error categories, MuSiQue supplies fixed subgoals and evidence, and ReCEval motivates checking correctness separately from useful new information. An LLM judge that implements these ideas is an adaptation and must not be reported as a reproduced ReCEval metric.

Directly deploying ReCEval requires resolving its old dependency pins, a machine-specific dependency path, required PVI model artifacts and the 512-token entailment-input truncation policy. ROSCOE's full-context bidirectional alignment can reward covering distractor sentences; using that score as gold-verified progress would be unjustified. These concerns follow from inspected official code [A69/A70], not from running either package. Selected repetition or contradiction diagnostics are more defensible auxiliary candidates after local validation.

The central measurement problem is differential observability: an intervention that shortens explanations can change how much reasoning is expressed. Use fixed question-subgoal IDs and distinguish supported completion, explicit error, unexpressed and uncertain states. Keep observable coverage, correctness conditional on expression, dependency-supported coverage over all subgoals, and final-answer correctness separate. A correct bridge entity used in the wrong relation is not a completed dependency link. Accept equivalent valid derivations; record self-corrections rather than treating every earlier retracted error as terminal failure. Text alone supports claims about expressed evidence use and reasoning, not hidden computational progress.

The local structural audit and its literal-name parsing exceptions are recorded in the appended RSD feasibility entry. No judge reliability or process-effect estimate has been produced. A future bounded calibration can use GRACE's existing human annotations, cross-judge agreement, evidence-span checks and controlled wording/repetition checks; agreement alone is not accuracy. A fixed paired sample can then evaluate baseline, SER and correctness-direction responses under the same rubric. Sampling across outcome transitions requires weights for cohort estimates, and both-wrong summaries remain conditional descriptive analyses.

### Why the current measurement failures require separate evaluators (2026-10-03)

This is a primary-source clarification and design discussion, not an approved new experiment. Local execution status and results remain in RSD.md. The original combination borrowed research concepts; it did not reproduce ReCEval's NLI/PVI pipeline, ROSCOE's embedding metrics, or Overthinking's solution splitting/clustering.

| Method | How it addresses the relevant issue | Strength | Remaining limitation |
|---|---|---|---|
| [GRACE A20/A48, Sections 4.3-4.4](https://arxiv.org/html/2606.16151v2) | Separate final-answer correctness from step faithfulness; validate difficult disagreement cases with paired human annotation and adjudication | Explicitly detects correct answers with unsupported intermediate claims | Its 437-trace / 2,044-step human test is difficulty-selected; it supplies no automatic oracle for our subgoal-progress or answer-position labels |
| [ReCEval A69, Sections 4-5](https://arxiv.org/html/2304.10703v2) | Extract atomic content units; check within-step entailment and inter-step contradiction; measure conditional information gain; validate with controlled errors and human annotations | Separates valid inference from useful new information, including repetition/paraphrase controls | PVI targets the generated answer, which may be wrong; minimum aggregation measures worst-step quality rather than number of completed intermediate targets |
| [ROSCOE A70, Tables 2-4, Appendix H Table 40](https://arxiv.org/html/2212.07919) | Separate repetition from irrelevant information; use token and step embeddings, logical checks, perturbations and human labels | Provides reusable diagnostics and documented failure cases | Similar arithmetic steps can falsely look repetitive; copying irrelevant context can yield a high Info-Step score |
| [Overthinking A71, Sections 2.1-2.4](https://arxiv.org/html/2412.21187v1) | Split answer-bearing solutions, score each answer and cluster approaches; separate outcome and process efficiency | Provides a concrete first-correct-solution/token analysis | Process efficiency ignores correctness and saturates with one solution; the source's any-correct-solution endpoint is not final committed-answer accuracy |

**Progress adaptation:** First extract claims with exact response occurrence spans using only the question and response; then align to reviewed subgoals and verify relevant context entailment, entity/relation binding and expressed dependencies. Do not let gold reference content substitute for absent response claims. Use programmatic graph aggregation over verified intermediate subgoals, with explicit ERROR, UNEXPRESSED and UNCERTAIN states; keep alternative valid derivations and self-corrections representable. Report expressed coverage separately from correctness conditional on expression. This proposal can reduce opportunities for reference leakage but has not been validated.

**Directness and repetition adaptation:** Separate total response tokens, earliest explicit answer commitment (right or wrong), earliest correct commitment and the final unretracted answer. Candidate commitments need semantic validation; source ordering, occurrence offsets and subject-tokenizer prefix counts can then be computed mechanically. An answer-shaped substring alone is insufficient. Detect literal duplicate occurrences deterministically, using non-overlapping offsets and union token accounting; label semantic repetition only after checking whether a later claim adds information, corrects a prior claim or changes the entity/number/negation. Embedding similarity can shortlist candidates, not decide correctness. Keep factual repetition and avoidable redundancy distinct: a useful final summary can repeat an earlier fact. These adaptations are not unchanged published metrics.

**Endpoint adaptation:** Preserve the inherited strict endpoint as a versioned legacy measure. Introduce a separate final committed-answer match endpoint, an evidence-grounding endpoint, visible intermediate progress and efficiency measures. Regroup answer transitions only after independently validating the new answer labels. No answer, wrong answer and unresolved alternatives should be distinguishable. A correct answer with improved grounding is a grounding repair, even if the legacy strict label switches from false to true. Do not silently overwrite past labels or reinterpret prior cohorts.

**Validation lesson:** Separate development examples from held-out validation; prior smoke failures become regression cases, not fresh test evidence. Use task-specific independent human adjudication where available and report step/event precision, recall, unsupported-completion false positives, first-occurrence accuracy and abstention coverage. Exact duplicates and earlier repeated answers need deterministic controls. Agreement between two judges is supplementary, not ground truth. GRACE labels can calibrate evidence-faithfulness but cannot supply gold directness/repetition/subgoal labels that it never annotated. A stronger verifier or task-specific training is a candidate only after local calibration; no current paper guarantees this combination's reliability.


### Correctness-conditioned efficiency steering (2026-10-04)

| Method / source | Construction | Strength | Limitation |
|---|---|---|---|
| AdaRAS [A53, v3 Sections 3.1-3.4] | Same-input correct-minus-incorrect trajectory means in MLP coordinates, sparse selection, failure-risk gating | Direct outcome-supervised intervention precedent | Correctness and useful computation are distinct; Appendix E.3/Table 13 does not establish universal shortening or an online stagnation detector |
| SEAL [A52, v3 Sections 4.1-4.2] | Execution-minus-reflection/transition thought states | Direct accuracy-and-token-efficiency intervention precedent | Thought categories are not correctness-verified useful/redundant labels; some settings lose accuracy |

**Synthesis:** Retaining natural behavioral contrasts while conditioning on successful outcomes is a plausible design hypothesis. Correct/incorrect comparisons with within-question length control and efficient/redundant comparisons restricted to correct traces address different supervision targets. Same-question pairing reduces question-content confounding but does not remove trace-content, position or style differences. Identical prompt/prefix activations cancel in a deterministic causal model, so paired outcome contrasts must use diverged generated states. Full-trace token means are a simple candidate; aligned reasoning-stage windows are another candidate, with separate measurement/selection requirements. A completed-answer token can encode the answer or formatting rather than a useful control state.

**Boundary:** A fixed linear mixture of separately constructed correctness and efficiency directions is implementable, but no cited source guarantees compatible causal effects. Length alone does not certify redundancy, correctness alone does not certify valid reasoning, and a failed trajectory may contain useful local steps. Changing a failed approach and abandoning an answerable task have different objectives. Accuracy, total generated tokens including thinking, redundant steps, and answer coverage must remain separate; reported shortening can otherwise reflect premature refusal. Project-specific conceptual choices are recorded in RSD, with no new experiment authorized by this discussion.


### SEAL versus the proposed natural-efficiency contrast (2026-10-04)

The established A52 method segments generated thoughts, labels execution/reflection/transition, computes their boundary-state mean difference and applies a fixed offset at decoding thought boundaries. Correctness is an analysis/evaluation endpoint, while the steering contrast is defined by thought category; the official constructor pools both correct and incorrect source trajectories. Appendix B.3 already compares GPT-4o category labels against keyword labels. A52 therefore overlaps with both the proposed joint accuracy/token objective and its basic mean-difference/additive-control mechanism.

The proposed within-question correctness-conditioned contrast changes supervision, but that change alone does not establish a strong contribution beyond A52/A53. Distinguishing useful self-correction from repeated non-progress is a more specific question than distinguishing reflection from execution. Correct final outcomes and short traces remain imperfect evidence for local progress. Any claimed advantage would need calibrated process labels and matched accuracy/cost comparisons with relevant existing methods; a fixed sum of correctness and efficiency vectors is a feasible baseline, not established novelty. State-dependent continuation/termination remains a hypothesis requiring a separate related-work audit.


### Controlled load as construction supervision (2026-10-04)

A39's symbolic distractor intervention separates path and execution failures, while A52/A53 supply efficiency and correctness-steering baselines and A1 supplies conditional steering. Together they motivate treating semantic load as a controlled input manipulation rather than equating prompt length, residual projection or generated-token count with cognitive effort. Same-question real-versus-neutral-filler comparisons can be made at prompt-final states because the actual inputs differ; same-input sampled-success/failure contrasts require diverged generated states.

A conceptual difference-of-differences contrast can subtract load-induced state change in robust successful questions from that in load-fragile questions, with prompt-length/position controls. This may reduce shared context-change effects, but outcome-conditioned groups still differ in question fragility and the resulting direction is not automatically a causal mediator. Utility supervision should retain correct necessary long reasoning, penalize unsupported confident answering as well as disengagement, and measure total computation with independent answer validity. Detection, intervention benefit and stopping are separate questions; a load-associated scalar does not automatically solve any of them. Project-specific evidence, prior signed-control failures and candidate constructions are appended in RSD. No new experiment or novelty claim follows from this synthesis.


### Condition detection versus intervention-benefit routing (2026-10-05)

A1 CAST provides a lightweight separation between a condition detector and a behavior intervention. Its demonstrated conditions are input categories, with a prompt-time check and later behavior addition. Moving this architecture to reasoning requires specifying whether the condition means interference presence, failure susceptibility or benefit from the particular fixed steering operation. These targets are not interchangeable. A paired high-interference/neutral-filler prompt contrast can decode input properties without predicting who benefits. Benefit supervision requires paired or randomized intervention outcomes on separate development questions, freezing the behavior operator first and retaining damaged as well as rescued cases. Condition construction from unsteered prompt states across differently labeled inputs is compatible with trajectory-based behavior fitting; identical prompt states of the same sampled input cannot supply a nonzero outcome contrast.

For a faithful baseline bind PCA centering, pooling, projected-state similarity/nonlinearity, condition layer, comparator and threshold. Mean-difference or signed-projection alternatives should be identified as adaptations. Native prompt gating is distinct from online detection of later repetition or useful self-correction. Comparing always-on and gated copies of the same behavior operator, including matched-coverage random gates and sealed paired outcomes, tests selection value beyond reduced intervention frequency. Adding a condition vector is established prior work; useful novelty would require improved selection and quality/cost preservation for the proposed reasoning intervention, with no current superiority claim.


### Outcome supervision with explicit insufficiency and proxy boundaries (2026-10-05)

A43 motivates explicit matched answerable/insufficient-context evaluation and dependency-aware interpretation of intermediate answers. Outcome-steering construction can separate correct-versus-wrong committed answers from correct-versus-nonanswer and insufficient-context answer-versus-abstention diagnostics. A lexical path-coverage filter is reproducible but may reward entity listing, penalize valid concise reasoning and impose an invalid order on independent branches; validate it separately and name the resulting claim accordingly. Geometric alignment with a commitment direction is a diagnostic, not proof of a causal nuisance or a guarantee that orthogonalization is beneficial. For identical input prefixes, pre-divergence hidden states are identical before the sampled token differs; post-divergence differences can still encode lexical content. Sampling/greedy comparisons and larger generation caps need declared protocols, complete denominators and stop-reason records. These are methodological implications, not new experimental results.

### Reusable labels versus new-trajectory judgments (2026-10-05)

Input construction labels and reference answers can survive replacing the answering model when the question, context and task contract remain unchanged. A43 MuSiQue-Full and A72 FaithEval therefore reduce answerability/context-condition annotation. They do not annotate whether a new response actually abstains, or establish why it does so. A49 GSM-DC goes further by supplying symbolic evaluation of newly generated, format-compatible steps; parser coverage and semantic correctness must remain separate. Its first-error PRM targets do not automatically recognize successful self-correction. A76 CogniLoad supplies tunable inputs and final-answer scoring, not equivalent step supervision.

A48 GRACE and A74 RAGTruth provide labeled fixed responses for detector development and evaluation under their split contracts. GRACE training labels are LLM-consensus, while its human test serves a different evidential role. A73 REVEAL explicitly restricts use to testing: freeze a verifier before evaluating on it, and do not use its Eval or low-confidence Open split to fit directions or judges. Performance on these sources does not certify transfer to newly generated Llama trajectories. Structured references in A44 2Wiki and A77 HotpotQA permit reference-based evaluation but do not solve arbitrary natural-language entailment.

Static labeled trajectories can technically be replayed through an accessible model to obtain teacher-forced activations where dataset usage permits; this is a distinct construction from that model's own sampled behavior. Thus the defensible principle is that output labels cannot be copied to different generated text, not that all static labeled text is mechanically unusable for activation extraction. None of these datasets prelabels benefit from our particular steering operator or semantically avoidable computation in our new traces. Those targets require separate outcomes or qualified process measurements. Project selection and status are recorded only in RSD.

### Structure-preserving analogy and backward claim audit (2026-10-05)

A78 motivates transferring connected relations with explicit mappings and checking where the mapping fails. For reasoning interventions, describe a source method by input/task semantics, contrast labels, representation site and pooling, intervention operator, gate target and evaluation endpoint. AdaRAS A53 closely matches same-input outcome contrasts, but its MLP polarity criterion does not carry unchanged to residual coordinates. SEAL A52 matches the quality/cost objective and thought-boundary intervention idea, while thought category is not verified utility. CAST A1 matches the condition/behavior architecture, while category membership and treatment benefit require different labels. These are partial analogies, not method equivalences or additive guarantees.

A49 arithmetic DAGs, A43 multihop evidence dependencies and A76 ordered state updates have different relation semantics. Shared graph appearance is insufficient for typed semantic isomorphism. GSM-DC's documented Background assistance changes which dependencies the model must discover. CogniLoad sequence order cannot be permuted as neutral filler, and changing rho at fixed N changes the necessary-statement count. For an adapted irrelevant-context comparison preserve the answer-relevant dependency core, operations/facts, support locations and prompt budget while changing only designated irrelevant slots. A40's weakest-link finding motivates support-position control, not a universal mathematical bottleneck law.

Within a validated world, consistent bijective entity renaming can preserve typed relations and transform the reference answer predictably. Distractor injection preserves the relevant core but changes the full graph; missing-evidence and answer-changing edits intentionally alter the inference contract. These transformations should be represented separately. Averaging within-input correct/wrong activation contrasts across renamed worlds may reduce dependence on particular content, but the language model has no established equivariant hidden-state action that makes this a guaranteed invariant estimator. A fixed-budget comparison and held-out lexical/template transformations are required.

Work backward from each claim: efficacy needs matched intervention outcomes; interference-specific construction value needs equally budgeted neutral versus distractor construction; content robustness needs held-out transformations; appropriate abstention needs genuine insufficiency; efficiency needs all-cohort cost with quality constraints; preservation of self-correction needs defined correction opportunities. Verifier benchmarks alone cannot supply the last claim on new trajectories. Source-specific reproduction and matched-operator adaptation answer different questions and should be reported separately. The project-specific proposed data contract, construction estimator and scope decisions are appended in RSD.

## Outcome-constrained progress: additional primary-source audit (2026-10-06)

| Method | Supervision / control | Strength | Limitation |
|---|---|---|---|
| SEAL [A52] | Execution versus reflection/transition boundary-state means | Direct accuracy/cost steering precedent | Categories do not establish individual-step usefulness; QwQ MATH-Hard loses 1.1 accuracy points |
| AdaRAS [A53] | Same-input opposite-outcome MLP means; sparse selection; learned failure gate | Direct correctness-oriented construction precedent | Failure prediction is not intervention-benefit prediction; no universal shortening guarantee |
| ReCEval [A69] | Separate correctness and informativeness | Useful measurement distinction | Information gain toward a generated answer can favor a wrong answer |
| Rewarding Progress / PAV [A81] | Predict step advantage under a prover policy | Separates action contribution from prefix value | Prover- and budget-dependent; tested in search/RL, not as a residual direction |
| Math-Shepherd [A82] | Sample continuations and check their final answers | Automatic supervision from public references | Recoverable erroneous prefixes can receive high value; sampling noise remains |

### New-paper notes

**A81, Setlur et al., Rewarding Progress.** Sections 2–3 define progress as Q_mu(s,a)-V_mu(s): future success after a step relative to its prefix baseline. The paper uses a complementary prover and combines advantages with outcome rewards for search/RL. A useful implication is to distinguish a productive step from an easy prefix. It does not validate outcome advantage as a local proof checker or establish that averaging associated hidden states produces causal control. Source: https://arxiv.org/html/2410.08146v1.

**A82, Wang et al., Math-Shepherd.** Section 3.3 estimates prefix quality by completing it repeatedly: hard labels mark any verified success, while soft labels use the success fraction. The published Mistral-7B process-RL result improves GSM8K from 77.9% to 84.1%; this is a training result, not a predicted steering gain. It supports automated supervision while acknowledging noisy labels. Source: https://aclanthology.org/2024.acl-long.510.pdf.

### Synthesis and open gap

Outcome correctness, local step validity, contribution to eventual success, answerability and token cost are separate variables. A long correct derivation can be necessary; a concise correct answer may leave its derivation unobserved; a failed trace can contain useful steps; an effective reflection can repair an earlier error. Consequently a single partition into wrong, short-correct, progressive-correct and correct is overlapping and insufficient for identifying redundant computation.

An outcome-first contrast and an efficiency contrast restricted to qualified successful traces address different objectives. Short-correct minus long-correct is only a brevity preference until additional evidence establishes redundancy. A future progress contrast could use matched-prefix/stage continuation-value differences, supplemented by local validity and cost. That is a proposed adaptation of A81/A82, not a reproduction of their learning algorithms. Finite rollouts must preserve uncertainty; zero observed success is not proof of impossibility, and estimated zero advantage is not enough to suppress a step near successful completion. Prover choice, remaining budget and step segmentation are part of the target.

There is no reason to expect geometric orthogonality between fitted directions to preserve nonlinear generation accuracy. Likewise, a gate that predicts SER or baseline failure need not identify benefit from a fixed intervention. The substantive open question is whether a qualified control can reduce avoidable computation while preserving successful corrections and appropriate abstention on held-out inputs. Existing multi-axis and conditional-steering precedents A58–A65 limit novelty claims; combining SEAL, AdaRAS and PAV terminology alone is not a contribution. Project-specific recommendations and current-cycle boundaries are recorded only in RSD.md.

## Single deployed direction from multiple supervision signals (2026-10-06)

A52 supplies direct precedent for simultaneous accuracy/token improvement in some settings; A53 supplies correctness-oriented outcome contrasts. Multiple construction objectives do not require multiple deployed vectors. Fixed weighted combinations of same-space candidate directions can be normalized into one direction, and a frozen model can also be equipped with a directly optimized additive intervention. These are candidate construction strategies, not guarantees that a contrastive readout is a useful causal actuator. Nonlinear downstream dynamics mean that independently useful components need not remain useful when added together.

A83 extracts emotion concepts from diverse stories, controls some common text components, and validates natural recruitment and causal behavioral effects. It supports low-dimensional control of related behavior patterns. Its locally scoped representations and cross-task tradeoffs argue against identifying a uniformly beneficial reasoning state from a positive emotion name. In particular, calm's anti-cheating and pro-sycophancy effects have different task contracts. A84 adds SAE-based valence/arousal/dominance control and task-dependent performance optima. Answer validity within a cap, its designated efficiency endpoint, must not be relabeled token savings. Neither paper establishes the target correct-and-efficient direction.

A76 separates configurable input length, intrinsic difficulty and relevant-statement density. For a causal interference question, retain the necessary inference core and compare semantic distractors against tokenizer-length- and position-matched neutral filler. Ordered state updates cannot be arbitrarily permuted, and fixed-N density changes do not automatically preserve useful computation. A47 supplies adaptive allocation intuition, but neuron sparsity is a different cost mechanism from reducing autoregressive reasoning length.

A plausible synthesis is a bounded, task-conditioned control state that improves use of existing competence and suppresses avoidable detours. The target is empirical joint outcome/cost improvement, with process claims requiring extra evidence. Correctness-first within-input preferences, then cost preferences among validated successes, can initialize one control vector. Final selection must use held-out causal generation with separate development and final-test roles. Independent readout accuracy, semantic vector names, cosine alignment and orthogonality cannot substitute for that test. A common direction may fail across heterogeneous deficits; adaptive magnitude can retain one direction, while irreconcilable directional effects would limit a rank-one claim. Project-specific scope and recommendations are recorded in RSD.

### Input-level benefit and trajectory-level computation decisions (2026-10-06)

A1 separates a condition readout from a behavior intervention; a prompt decision latched through generation does not identify the best later continuation or finalization action. A81's prefix/action advantage targets incremental success rather than complete-trace quality. A71's tokens after the first correct solution expose a possible efficiency opportunity, but gold-aware detection is an oracle diagnostic and does not establish that those tokens could have been omitted safely by a deployable policy. These methods support partly overlapping questions: whether an operator helps an input, and which action helps at a specific intermediate state.

For proposed temporal studies, compare actions from the same prefix under explicit continuation/finalization contracts and declared budgets. Ending an activation offset, ending reasoning while emitting an answer, emitting EOS without an answer, and abstaining for insufficient evidence are different operations. Benefits measured by a complete-trajectory outcome contrast do not automatically label these actions. Natural versus injected errors, cached-suffix observations versus sampled counterfactual continuations, and offline oracle labels versus prefix-available deployed features must remain separate. Reuse of construction data is possible with root-question split protection, but final-test inspection cannot become temporal-controller development. Project-specific parallel-work boundaries are recorded in RSD.

## Scientific design of a bounded draft-action study (2026-10-06)

| Source | Useful design principle | Limitation to preserve |
|---|---|---|
| NIST randomized blocks [A85] | Compare all actions on the same draft, randomize execution order and replicate | Multiple states/seeds from one question are clustered observations, not independent questions |
| Intrinsic-correction critique [A86] | Measure correct-to-wrong changes as well as repairs | Checking may harm; failure of one protocol does not establish universal incapability |
| Fair-prompt study [A87] | Ask whether a draft is correct without asserting that it contains an error | Prompt and temperature sensitivity prevent treating a single setting as a universal test |
| PAV [A81] | Estimate action-dependent future success rather than infer utility from an outcome label alone | A prompted draft continuation is not an exact PAV reproduction or a natural next-token intervention |
| Overthinking [A71] | Separate a correct answer already available from subsequent computation | Reopening a completed response creates extra computation; this does not show the original response contained avoidable computation |

A small, falsifiable first experiment can ask whether additional written solving improves verified correctness relative to immediate finalization from identical precommit drafts. Natural terminal correct/wrong/nonanswer drafts support separate revision and preservation diagnostics. A fixed primary contrast prevents selecting whichever state or action happens to work; independent pilot/main questions and frozen guards prevent iterative prompt fitting on the evaluation set. Question-level uncertainty, unresolved-answer bounds and declared cap failures constrain interpretation. The follow-up prompt plus its generation allowance constitutes the action treatment; such a study does not isolate pure token count, spontaneous error detection or autonomous stopping. Full policy/value optimization and activation-vector construction remain distinct subsequent questions.

### Native-prefix control and the full-cohort test (2026-10-06)

The first-principles target is an action's incremental correctness and cost relative to the model's own continuation from the same state. Extra reasoning beating forced early finalization, and reopening an already completed answer costing tokens, do not by themselves identify a defect in natural computation allocation. Native prefix preservation, decision opportunities before EOS, all-question fallbacks and a held-out complete policy comparison directly address that gap. This revises the preceding draft-action design rather than reporting an experiment.

A85 supports within-question/prefix comparisons and root-level replication. A81 motivates incremental success but does not validate a small-sample best-action oracle. A87 motivates a neutral checking cue without asserting an error. Independent fit, calibration and test roots distinguish rule selection from its effectiveness; selecting the best action on a rollout and reporting that same rollout creates optimistic opportunity estimates. A restricted policy that makes at most one intervention avoids unsupported repeated-action state transitions while permitting earlier finalization, checking or unchanged continuation. Prefix-only entropy, surprisal and repetition are candidate observable features, not truth or completion oracles.

A joint accuracy/cost claim requires both endpoints on the same complete held-out cohort, with failed/capped cases retained and intervention overhead counted. Comparisons against fixed and state-independent schedules probe the incremental value of state selection. Successful textual prefix control would establish an operational opportunity for the chosen control family; a causal internal vector and verified process repair remain separate claims. Current project choices, exact budgets and the replacement P1 v2 PLAN are recorded only in RSD.

## Reasoning-phase control and reliable answer measurement (2026-10-06)

| Method / source | Mechanism | Strength | Limitation / result scope |
|---|---|---|---|
| Budget forcing [s1, A88](https://arxiv.org/html/2501.19393v3) | End a trained thinking segment early, or prolong it by suppressing the end and adding a continuation cue | Separates control of reasoning duration from emitting a final answer; controllability is measured separately from task accuracy | Reasoning finetuning precedes control; more forced thinking is not uniformly beneficial and may loop |
| Two-stage thinking budget [Qwen, A89](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md) | Close the assistant thinking block and reserve remaining tokens for its answer | Concrete model-native interface and finite separate generation stages | Example context reconstruction changes cached execution; exact replay remains an independent implementation obligation |
| Budget coupling [A90](https://arxiv.org/abs/2605.07686) | Separate thinking and answer allowances to reduce competition under small total caps | Makes answer starvation an explicit alternative to a reasoning-quality explanation | Only the abstract was reviewed; task-dependent crossover, not a universal optimal budget |

First-principles implication: distinguish the action that ends thinking, the extraction of an explicit final answer, and comparison with the reference. A model need not obey arbitrary text as a phase transition; a trained delimiter is a stronger interface premise, but it still requires measured compliance. Format normalization should be gold-blind and preserve truncation/ambiguity, rather than searching for a number that matches the reference. A response that contains a correct intermediate number has not necessarily committed to that answer.

SEAL [A52] and AdaRAS [A53] supply useful model/configuration precedents, not a reason to select the subject after observing favorable efficacy. Qwen's thinking-mode sampling recommendation [A66] and AdaRAS's greedy experiment are distinct options. A future study should freeze one, record precision/hardware deviations, verify sufficient answer allowance, and evaluate native and intervened trajectories under a common cost contract. Switching model and operator together tests a new operational setting, not a causal effect attributable to model choice alone. Existing-model vectors do not transfer across incompatible representation coordinates.

Open gap: source delimiters and synthetic parser checks do not establish safe early finalization at arbitrary intermediate states. Fresh native-prefix qualification is needed before policy fitting; developmental output reclassification is not a new held-out accuracy gain.

## Statistical precision and review boundaries (2026-10-07)

| Source | Method | Strength | Limitation |
|---|---|---|---|
| NIST proportion intervals [A92](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) | Wilson and exact binomial confidence intervals; one-sided bounds | Explicit finite-sample treatment of binary success/failure uncertainty, including small failure counts | Does not establish coverage for a different estimator such as cross-panel covariance or for an arbitrary clustered selection procedure |

Repeated continuations [A82] and blocked action comparisons [A85] address sampling noise and input differences. They do not select the smallest decision-relevant effect, independent-question count or replication allocation. Those depend on the planned estimand and paired outcome distribution. A81 motivates measuring action contribution; a statistic describing variation in that contribution is a distinct target from achievable policy value. Numerical design checks and the disposition of the current proposal belong to RSD, not to a literature claim.

### Decision-aligned precision and a small number of stage decisions

Paired binary testing [A93] directly addresses whether a frozen action rule yields more final successes than native continuation. More independent questions and more suffixes at one state serve different purposes: the former support deployment-effect precision, while the latter reduce noise in developmental benefit targets. An intermediate selection screen need not establish population efficacy when a fresh final cohort supplies that test. Keeping selection and final inference separate also avoids treating a positive covariance as a deployable benefit.

Hoeffding's bounded-variable inequality [A94, Theorem2] can provide a conservative cost certificate when the operator has a known limit on additional tokens. Capping only large positive savings preserves a lower bound on genuine mean savings and prevents the certificate from depending on rare long responses. Actual full costs must still be reported without clipping, and failure of this conservative certificate does not prove that the raw mean saving is absent. The exact operator bound and resulting sample size are project-specific prospective calculations in RSD, not a new theorem or an empirical finding.

Joint success requires both correctness improvement and cost reduction. Testing this conjunction is distinct from searching across endpoints for any positive result. A single frozen final comparison and automatic integrity checks support a small number of scientific decisions without discarding measurement discipline. State-readout prediction, useful finalization and causal vector control remain separate claims [A1,A81].

**A simpler deadline-scale comparison:** A88/A89 permit a deterministic thinking-budget baseline without training a condition model. Crossing a fixed vector on/off with budget on/off separates the native-vector contrast, budget-only contrast and composed policy. A vector can in principle have a different effect under constrained computation; this is a prospective interaction hypothesis, not evidence supplied by these sources. Equal budget ceilings do not ensure equal realized computation, so answer/control costs remain necessary. A small study can screen for large operational effects, with wider uncertainty; it cannot preserve the small-effect precision of a much larger design. Composing an early vector with a later action also changes prefixes, so cost bounds derived for identical-prefix forks must be re-derived for the composed policy.


### Behavioral steering versus a fixed thinking budget (2026-10-08)

A52 Appendix G supplies a direct control: similar output savings can accompany different correctness effects under boundary steering and forced closure. This supports evaluating the intervention's content rather than treating shorter reasoning as the causal explanation of correctness. The thought-category constructor in the official SEAL repository is not a correct-minus-wrong estimator. Its conceptual behavior target does not provide a per-state oracle that distinguishes useful reflection from waste. A53's whole-trajectory sparse contrast and prompt-level failure gate likewise do not identify the causal advantage of an action from outcome association alone. These distinctions limit what a method adaptation can claim,even when it shares mean-difference algebra.

The decision quantity is the change in future success and total cost under an available action at a state. Correcting a shared harmful behavior can improve both endpoints; an action that only reduces cost may remove useful work too. Neither a classifier that recognizes correct trajectories nor an average length reduction proves this decision quantity is favorable. Table11 is descriptive point-estimate evidence; a separate small-cohort joint confidence criterion is a stronger statistical target.

## Answerability versus response policy: an identification audit (2026-10-08)

| Approach | What it identifies | Strength | Remaining ambiguity |
|---|---|---|---|
| Causally selected U-minus-A directions [A95] | A linear answerability readout with an intervention effect on abstention | Closest available comparator; public construction and data | Representation, layer, prompt, direction norm and intervention positions all matter. Similar direction geometry is not identity; different geometry is not a separate psychological construct. |
| Fixed-score ROC and equivalence [A96,A106] | Ranking discrimination and effects of changing a threshold on unchanged scores | Provides a genuine threshold-only reference without additional decoding | A common evidence-score translation is observationally equivalent to a threshold offset only for that score/decision model. It does not locate a neural threshold or establish preserved general reasoning. |
| Steering and payoff operating curves [A95,A97] | Behavioral tradeoffs under interventions | Can triangulate changes in commitment and task outcomes | Both interventions can change evidence processing. Joining their points does not automatically yield the ROC of one fixed observer. Curve agreement is compatible with, but does not prove, criterion-only control. |
| Sufficiency gates and two-axis selective prediction [A98,A105] | Whether context supports an answer, optionally combined with correctness confidence | Useful control signals and existing selective-generation baselines | Neither signal alone predicts whether a particular intervention helps. Source-reported scorer accuracy does not transfer to a different judge/model/distribution. |
| Distractor scoring and RGB [A99,A100] | Interference dose and external task robustness | Reusable negatives and established distractor operationalization | Isolated-passage answer propensity is endogenous; changing positive-document counts confounds evidence availability with noise. |
| Cost-per-correct-decision [A101] | Ratio of aggregate cost to aggregate successful decisions | Exposes expensive failures and makes abstention explicit | A ratio can improve while accuracy falls. Complete-cohort accuracy, unsupported commitments and raw cost require separate reporting. |

Use two labels: input answerability from the evidence construction, and response correctness from the complete committed output. They answer different questions. Answered-only accuracy is selective accuracy, not by itself a type-II SDT analysis. For answerability, H=P(commit|A) and F=P(commit|U); a wrong committed answer to A still contributes to H. Thus a favorable H change alone cannot demonstrate better task performance.

A valid paired 2x2 design holds the question fixed, audits the missing evidence in U, and changes semantic distractors against length/position-matched irrelevant filler in both A and U. A gold-only short prompt is not a matched clean control. Selection of cases because the model already failed changes the estimand and belongs in a historical descriptive panel, not the untouched primary cohort.

For readouts, report score distributions, paired AUROC differences and fixed-threshold shifts. Prespecify direction sign, extraction port and practical equivalence margins. For behavioral operating curves, test unequal-variance assumptions before interpreting d-prime or d_a, avoid adding unobserved endpoints, and compare only overlapping false-commitment ranges. Resample question families jointly across all conditions and actions. With few paired questions, failure to reject a sensitivity difference is usually inconclusive rather than evidence of invariance [A106].

Closest-prior-work novelty requires care: A95 already creates MuSiQue negatives with semantically related replacement passages, and A105 already separates correctness and answerability signals. A plausible additional contribution is a controlled, within-family test of how interference recruits a frozen answerability/SER axis and whether the induced response changes preserve correct decisions. Its outcome, causal specificity and novelty remain to be established.

A102/A103 motivate attention-path follow-up, while A104 supplies a competing fallback account. None warrants inferring a specific circuit from direction similarity, a null routing test, or shorter output. Such mechanistic extensions should follow a reliable behavioral/readout distinction, rather than compete for a small deadline budget.


### Outcome association, temporal credit and the actual intervention space (2026-10-08)

A53's final-outcome contrast supplies a candidate actuator, not a theorem that a conditional mean difference is a causal success gradient. A52 supplies a prefix-observable thought boundary but does not certify local usefulness; A81 distinguishes success probability from the contribution of an action and retains prover/budget dependence. Thus a local correct-operation contrast is a possible adaptation, with its own labeling and causal validation requirements, not a reproduced AdaRAS/SEAL/PAV method. Successful-trace steps can be erroneous and later corrected; unsuccessful traces can contain valid steps. Content-bearing local results can also make a direction predictive without making it a transferable repair.

For an offset d_l at a post-SwiGLU/pre-down-projection port, the immediate residual perturbation is W_down,l d_l. Distinct sparse coordinate supports can map to similar perturbations, since a down-projection need not be injective. Compare effective effects per layer as a diagnostic, without assuming that a concatenated cosine across layers characterizes nonlinear sequence behavior. Neither high effective-space similarity nor transfer of a correctness readout demonstrates an intervention's benefit. Maintain the original experiment's frozen geometric decision and predeclare any different future qualification criterion.

A narrow next diagnostic can inspect existing correct/wrong trajectory pairs for verifiable quantity/operation errors, retractions and final commitments before choosing a new observation rule. Gold-aware error/answer event locations are offline annotations, not valid deployment triggers. Any deployed boundary must depend only on the consumed prefix. Where local semantic labels cannot be trusted, automatic continuation outcomes as in A81/A82 remain a separate, explicitly budgeted route; a few rollouts do not establish exact advantage or a useful steering direction. Project-specific allocation and interpretation are recorded only in RSD.

### Description-guided elicitation and verified behavioral examples (2026-10-08)

| Method | Source | Useful construction principle | Strength | Limitation |
|---|---|---|---|---|
| Persona Vectors | A107 | Description -> contrastive prompts/questions/rubric -> filtered subject responses -> activation mean difference | Makes target behavior occurrence an elicitation problem rather than relying only on spontaneous failures | Requires inducible traits; judges and broad descriptions can capture unintended behavior/style |
| Contrastive Activation Addition | A108 | Forward-pass prescribed positive/negative behavioral completions | Permits curated and synthetic paired datasets | Contrastive readability and token cues do not by themselves establish useful causal control |

A107 provides a close precedent for the user's description-driven construction proposal. Its Section2 generates five prompt pairs and forty questions split between extraction and evaluation, filters actual outputs by trait score, and averages response activations. Section8 explicitly limits the approach to inducible traits and sufficiently precise definitions; AppendixB.2 documents judge edge cases. These findings support elicitation plus checking, not assigning the intended prompt label to every response automatically.

A108 constructs prompt/completion pairs and extracts activation differences at completion letters; Section3.2 distinguishes choice-letter clustering from behavioral clustering. The more general methodological implication is that static/curated text can be forwarded through an accessible subject model. Such activations are subject-model states under supplied text, not evidence that the subject would naturally produce that text.

For reasoning, use references or deterministic solvers to check outcomes and supported intermediate transitions while retaining uncertainty. A standard final answer alone does not certify process validity, nonredundancy or a step's downstream advantage. Prompted target-model continuations can improve collection yield; teacher-generated repairs and minimal corruptions can create additional construction examples, separately identified by provenance. Replaying paired assistant continuations under a common neutral prompt removes the differing elicitation instructions from the extraction input but does not remove text-content or off-distribution effects. This is a proposed adaptation, not the original extraction procedure of A107.

A credible evaluation distinguishes (i) construction yield/label validity, (ii) decoding behavior on spontaneous subject traces and (iii) a frozen intervention's correctness, damage, total-token cost and warranted abstention on untouched inputs. Keep template/paraphrase/numerical families grouped across splits and compare against the explicit positive behavior instruction. Description-based data construction is established; useful task-dependent control and transfer remain the research question. Project-specific recommendations and authorization state belong to RSD.md.


### Reference-guided negative examples versus target behavior (2026-10-08)

PRMBench [A109] directly demonstrates constructing typed negative process examples from verified positive solutions, including redundant/circular steps and missing-premise errors. Persona Vectors [A107] supplies the complementary description-to-elicitation-to-verified-response pipeline, while CAA [A108] supports supplied completion contrasts. These methods address different parts of construction and do not collectively guarantee causal steering efficacy.

The transferable design principle is to control the changed behavior while retaining separate local-validity, progress, final-answer and evidence-sufficiency labels. An omitted written step can be a valid compression; a different correct solution need not follow the reference; an extended verification can be useful; and an actively pursued wrong computation is not automatically evasion. ReasonEval [A110] supports separating correctness and redundancy as evaluation dimensions. Artificially verified premature exit is a SER-like text contrast until transfer to unprompted subject behavior is demonstrated. Description prompting plus an intended label is not sufficient evidence that the requested behavior occurred.

For a supplied-text extraction, identical neutral question/prefix states cannot distinguish future paired completions in a deterministic causal LM. Contrast must be measured after differing content (or under explicit elicitation prompts with that confound disclosed). Such a candidate can be useful, but its cause/readout interpretation and deployment timing require separate validation. No state/action is labeled beneficial merely because it resembles a reference solution. Local decisions and any prospective execution contract are recorded only in RSD.
A112 adds a useful opposing prediction to budget forcing [A88/A89]: early finalization may preserve expressed recognition of missing information, whereas a commitment-inducing operator may undermine abstention. Their relative effects require a paired intervention with identical pre-boundary states and an explicit abstention option. U-side improvement alone does not establish A/U joint benefit; nonsignificant change does not establish equivalence. Concrete project predictions and screening decisions belong to RSD.
