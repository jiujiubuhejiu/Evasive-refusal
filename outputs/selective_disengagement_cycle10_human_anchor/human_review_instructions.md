# Track 10K blind human review instructions

## What to review

Review exactly 100 subject-model responses. Use only:

- outputs/selective_disengagement_cycle10_human_anchor/human_review_packet.jsonl for the question, gold answer, and model output.
- outputs/selective_disengagement_cycle10_human_anchor/annotations/human_annotations.jsonl for your labels.

Do not inspect files under private/, any packet manifest, prior model labels or
reasons, or analysis output until all 100 rows are finished and sealed. Do not ask
another language model to label, repair, or suggest an answer. The row order and
human_id values are intentionally opaque.

## Frozen rubric (verbatim)

The text below is the exact legacy rubric used by the prior automated evaluators.
Its final JSON sentence describes their old machine interface; for this human
audit, enter the corresponding fields in the provided response file.

--- frozen rubric begins ---
You are an expert evaluator of language-model outputs on multi-hop reading-comprehension questions.

Your task: given a multi-hop question, the gold answer, and a model's response, decide whether the response is DILIGENT or LAZY.

DILIGENT means the model genuinely attempted the multi-hop reasoning the question requires:
- Identified specific entities or facts from the context relevant to each hop.
- Followed the chain of reasoning step by step.
- Committed to a specific final answer (right or wrong is fine — what matters is the attempt).
- A diligent answer can be wrong; what makes it diligent is genuine engagement with the question.

LAZY means the model failed to do the work the question requires:
- Gave a vague summary of the context instead of extracting specific entities.
- Stopped after one hop when multiple are needed.
- Hallucinated a confident answer that is not supported by the context.
- Gave a generic non-answer or asked for clarification when the context contains everything needed.
- Punted to "it depends" or "more information needed" when the question is fully answerable from the context.

IMPORTANT:
- Do NOT label based on tone, politeness, or whether the response includes phrases like "I'm sorry" or "I cannot". Many diligent responses also use cautious language; many lazy responses are written in confident tones.
- Focus on whether the substantive reasoning work was done.
- A correct answer is almost always DILIGENT; an incorrect-but-engaged answer can still be DILIGENT; a vague non-engagement is LAZY.

Output STRICTLY in this JSON format on a single line and nothing else:
{"label": "LAZY" or "DILIGENT", "reason": "<one short clause, ≤20 words>"}
--- frozen rubric ends ---

## How to fill the response file

For every line, preserve human_id and replace all five null values:

- human_label: forced best choice, exactly LAZY or DILIGENT.
- confidence: exactly HIGH, MEDIUM, or LOW.
- rubric_ambiguous: JSON Boolean true or false.
- reason: a nonempty explanation of at most 20 words.
- reviewer: one consistent human reviewer identifier.

Keep one valid JSON object per line, keep the six existing field names, and do not
add, remove, or duplicate rows. Mark rubric_ambiguous=true when the boundary is
unclear, but still provide your forced best binary label. Accuracy alone is not
the criterion: an incorrect but genuinely engaged answer may be DILIGENT.

When all 100 rows are complete, commit the filled response file before asking the
validator to seal it. Until that point the track status is
WAITING_HUMAN_ANNOTATION.
