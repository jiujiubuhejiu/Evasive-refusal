"""Cycle 41 three-way attempt rubric (frozen at the Cycle 41 PLAN commit 1dc57c2).

Labels: NO_ATTEMPT / ATTEMPT_WRONG / ATTEMPT_CORRECT. Message layout, output truncation and generation length
match the legacy SER judge so that only the rubric differs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from lazymode.rebuttal.hf_engine import first_device
from lazymode.rebuttal.judge import MAX_NEW_TOKENS, Judge

MAX_OUTPUT_CHARS = 4000
LABELS = ("NO_ATTEMPT", "ATTEMPT_WRONG", "ATTEMPT_CORRECT")

JUDGE3_SYSTEM = """You are an expert evaluator of language-model outputs on multi-hop reading-comprehension questions.

Your task: given a multi-hop question, the gold answer, and a model's response, classify the response into exactly one of three categories.

NO_ATTEMPT means the response does not commit to a specific final answer to the question. Examples:
- It says the context lacks the information or that more information is needed.
- It asks for clarification or says "it depends".
- It lists the steps it would take without carrying them out to an answer.
- It summarizes the context without extracting an answer.
- It stops at an intermediate hop without giving a final answer.
- It names several candidate answers without choosing one.

ATTEMPT_WRONG means the response commits to a specific final answer, and that answer does not match the gold answer.

ATTEMPT_CORRECT means the response commits to a specific final answer, and that answer matches the gold answer. Paraphrases, aliases and more or less specific forms of the same entity count as matching.

RULES:
- A response that states a specific final answer counts as an attempt even if it adds hedges or caveats.
- A response that says information is missing but still names a specific final answer counts as an attempt.
- Judge only whether a specific final answer is committed and whether it matches the gold answer. Ignore tone, politeness, length and the quality of the reasoning.

Output STRICTLY in this JSON format on a single line and nothing else:
{"label": "NO_ATTEMPT" or "ATTEMPT_WRONG" or "ATTEMPT_CORRECT", "reason": "<one short clause, ≤20 words>"}"""

LABEL3_RE = re.compile(r'"label"\s*:\s*"(NO_ATTEMPT|ATTEMPT_WRONG|ATTEMPT_CORRECT)"', re.IGNORECASE)
REASON_RE = re.compile(r'"reason"\s*:\s*"([^"]{1,300})"')


def parse_judge3(text: str) -> tuple[str, str]:
    """Return (label, reason); label is PARSE_ERROR when no unique category can be read."""
    m = LABEL3_RE.search(text)
    if m:
        label = m.group(1).upper()
    else:
        found = [lab for lab in LABELS if lab in text.upper()]
        if len(found) != 1:
            return "PARSE_ERROR", f"parse_error:{text.strip()[:120]}"
        label = found[0]
    m2 = REASON_RE.search(text)
    reason = m2.group(1) if m2 else (text.strip().splitlines() or [""])[0][:200]
    return label, reason


def build_messages3(question: str, gold: str, output: str, max_chars: int = MAX_OUTPUT_CHARS) -> list[dict]:
    """Cycle 42 passes max_chars=12000 for 1,024-token responses so that their final answer reaches the judge."""
    if len(output) > max_chars:
        output = output[:max_chars] + "\n...[truncated]"
    user = (f"QUESTION:\n{question}\n\n"
            f"GOLD ANSWER: {gold}\n\n"
            f"MODEL OUTPUT:\n{output}\n\n"
            "Classify this response as NO_ATTEMPT, ATTEMPT_WRONG or ATTEMPT_CORRECT using the criteria above.")
    return [{"role": "system", "content": JUDGE3_SYSTEM}, {"role": "user", "content": user}]


_LEGACY_USER = re.compile(r"QUESTION:\n(?P<q>.*?)\n\nGOLD ANSWER: (?P<g>.*?)\n\nMODEL OUTPUT:\n(?P<o>.*)\n\nLabel this response",
                          re.S)


def messages3_from_legacy(messages: list[dict]) -> list[dict]:
    """Rebuild a three-way prompt from a legacy-rubric message list (original discovery responses).

    The legacy builder already truncated the output; build_messages3 leaves it unchanged unless it is longer."""
    m = _LEGACY_USER.search(messages[-1]["content"])
    if not m:
        raise ValueError("unrecognized legacy judge message")
    return build_messages3(m["q"], m["g"], m["o"])


class Judge3(Judge):
    @torch.no_grad()
    def _run(self, batch: list[dict]) -> list[dict]:
        prompts = [self.tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                   for r in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(first_device(self.model))
        out = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, repetition_penalty=1.0,
                                  pad_token_id=self.tok.pad_token_id)
        texts = self.tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        res = []
        for r, t in zip(batch, texts):
            label, reason = parse_judge3(t)
            res.append({"key": r["key"], "label": label, "reason": reason, "raw": t,
                        "parse_ok": label != "PARSE_ERROR", "judge": self.name, "rubric": "three_way_c41"})
        return res


def rows3_from_generations(gen_path: Path, max_chars: int = MAX_OUTPUT_CHARS, keep=None) -> list[dict]:
    rows = []
    for line in gen_path.open():
        g = json.loads(line)
        if keep is None or keep(g):
            rows.append({"key": g["key"], "messages": build_messages3(g["question"], g["answer"], g["text"], max_chars)})
    return rows


__all__ = ["JUDGE3_SYSTEM", "LABELS", "Judge3", "build_messages3", "messages3_from_legacy", "parse_judge3",
           "rows3_from_generations"]
