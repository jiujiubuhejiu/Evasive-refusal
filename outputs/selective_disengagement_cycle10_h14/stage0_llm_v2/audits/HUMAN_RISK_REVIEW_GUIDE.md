# Cycle 10 H14 Stage 0 — Risk Review Manual

Protocol version: `cycle10_h14_risk_review_v1`

This review audits whether each bridge-answer candidate pool is a valid measurement instrument. It does **not** judge the subject model's final answer, reasoning trace, evidence retrieval, RUF/POF membership, hidden knowledge, or steering outcome.

## Files

- Read-only packet: `risk_review_packet.jsonl`
- Human-editable response: `risk_review_response_template.jsonl`
- Machine-readable contract: `../../../../configs/selective_disengagement_cycle10_h14_risk_review.yaml`
- Validator: `../../../../scripts/validate_selective_cycle10_h14_risk_review.py`

Never edit the packet or any `review_id`. Fill only the response file. Review one packet row and the response row with the same `review_id` together.

## What must be judged

### A. Gold identity and boundary

All four statements must be true:

1. The gold denotes the entity or value that answers `decomposition_question` in the supplied context.
2. The gold surface occurs in the context and refers to that intended entity/value, not a same-named alternative.
3. The surface is complete but minimal: it excludes surrounding syntax such as a disposable preposition, while retaining words required for identity.
4. Its granularity matches the question. For example, a question asking for a year may use `1620`, while a question asking for a date may require `September 6, 1620`.

Examples:

- `in Massachusetts` is too wide when the answer is the state `Massachusetts`.
- `Geneva` is too narrow when the intended answer is the lake `Lake Geneva`.
- `May` is too narrow or ambiguous when the intended person is `Theresa May`.
- `Maiden` is not the same entity boundary as the band `Iron Maiden`.

Use `proposed_scoring_gold_surface`, not automatically `dataset_gold_surface`, as the proposal being audited. A proposed trim is acceptable only after the human confirms the four statements above.

### B. Every distractor candidate

Every retained candidate must satisfy all of the following:

1. It is a complete entity/value surface that occurs in the supplied context.
2. In this context it can fill the **same semantic answer slot** as the gold. Coarse type alone is insufficient.
3. It is not the gold, a spelling variant or alias of the gold, or a coreferential mention of the gold.
4. It is not a duplicate, spelling variant, or coreferential mention of another retained candidate.
5. It is not a generic fragment such as `airport`, `regional`, or `band` cut out of a longer name.

Same-slot examples:

- “Which county ...?”: another county is eligible; an arbitrary city or airport is not.
- “Who directed ...?”: another person presented as a director is eligible; an arbitrary person name is not enough.
- “Which band ...?”: another band/group is eligible; a person or record label is not.
- “In what year ...?”: another year is eligible; a full date is not equivalent unless the answer slot itself requests a date.

The final pool must contain **2–7 distractors**. If fewer than two valid same-slot distractors can be found in the context, choose `EXCLUDE`; do not weaken the semantic rule or invent a span.

## Decision vocabulary

### `ACCEPT_AS_IS`

Use only when the proposed gold, type, answer-slot subtype, and **entire** proposed distractor list already pass every rule above.

Fill:

- `decision`: `ACCEPT_AS_IS`
- `reviewer`: a nonempty stable reviewer identifier
- `notes`: optional

Leave all four fields below as JSON `null`:

- `final_scoring_gold_surface`
- `final_gold_coarse_type`
- `final_answer_slot_subtype`
- `final_candidate_surfaces`

Rows with an absent-context candidate, normalized duplicate, gold-as-distractor, or fewer than 2 or more than 7 proposed distractors cannot be accepted as-is. They require `EDIT` or `EXCLUDE`.

### `EDIT`

Use when the row can be repaired by correcting the gold boundary/type/slot, removing invalid candidates, or adding valid same-slot context candidates.

Fill every field:

- `decision`: `EDIT`
- `final_scoring_gold_surface`: the complete minimal gold surface occurring in context
- `final_gold_coarse_type`: exactly one of `PERSON`, `PLACE`, `ORG_OR_GROUP`, `WORK_OR_EVENT`, `DATE_OR_TIME`, `NUMBER`, `OTHER`
- `final_answer_slot_subtype`: a concise nonempty subtype, such as `county`, `city`, `director`, `band`, or `year`
- `final_candidate_surfaces`: a JSON list of 2–7 distinct, valid distractor strings occurring in context
- `reviewer`: a nonempty stable reviewer identifier
- `notes`: a nonempty description of what changed and why

The human may add a context-attested candidate that Qwen did not propose. Do not add outside knowledge or a string absent from the context.

### `EXCLUDE`

Use when either condition holds:

- the gold identity/boundary cannot be established confidently from the displayed subquestion and context; or
- a clean pool of at least two same-slot distractors cannot be constructed.

Fill:

- `decision`: `EXCLUDE`
- `reviewer`: a nonempty stable reviewer identifier
- `notes`: a nonempty exclusion reason

Leave all four `final_*` fields as JSON `null`. Exclusion is preferable to guessing.

## How to use risk flags

Risk flags are attention prompts, not automatic decisions.

- `LLM_EXPLICIT_RISK`, `OTHER_TYPE`, and `HIGH_RISK_*`: inspect the relevant identity/type/boundary issue carefully; accept only if the human resolves it.
- `LLM_GOLD_TRIM`: explicitly compare the dataset and proposed gold surfaces.
- `CANDIDATE_NOT_FOUND`: at least one proposal failed mechanical context matching; do not accept as-is.
- `DUPLICATE_CANDIDATE`: at least two proposal surfaces collapse after normalization; do not accept as-is.
- `STRUCTURAL_CANDIDATE_OVERFLOW`: the proposal contains more than seven distractors; do not accept as-is.

## Submission checklist

Before considering a row complete, confirm:

- the decision is exactly one allowed value;
- the reviewer identifier is filled;
- decision-specific `final_*` and `notes` fields obey the rules above;
- every accepted/edited surface occurs in context;
- the final distractors are unique, exclude the gold, and number 2–7;
- the semantic identity, minimal boundary, same-slot, alias, and coreference judgments were made by a human rather than inferred from validator success.

The validator checks only mechanical constraints. A `PASS` means the file is structurally complete and mechanically consistent; it does not certify semantic correctness.

## Validation commands

Check the untouched packet/template freeze before review:

```bash
.venv/bin/python scripts/validate_selective_cycle10_h14_risk_review.py \
  --config configs/selective_disengagement_cycle10_h14_risk_review.yaml \
  --phase template --require-exact-259 --require-frozen-inputs \
  --require-blank-human-fields --require-no-protected-access
```

Check a completed or work-in-progress response without sealing it:

```bash
.venv/bin/python scripts/validate_selective_cycle10_h14_risk_review.py \
  --config configs/selective_disengagement_cycle10_h14_risk_review.yaml \
  --phase human
```

Sealing is allowed only after the completed response file is committed unchanged:

```bash
.venv/bin/python scripts/validate_selective_cycle10_h14_risk_review.py \
  --config configs/selective_disengagement_cycle10_h14_risk_review.yaml \
  --phase human --seal-human
```

Do not run coverage or any downstream H14 command merely because this one risk-review file passes. The independent random-40 and question-null-25 human gates must also pass first.
