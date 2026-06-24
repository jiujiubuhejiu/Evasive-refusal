"""Evaluation metrics for LM-E steering.

Three orthogonal lazy-behavior signals (report each separately, do not collapse):
  - refusal:  explicit "I can't / I'm sorry / as an AI" — strongest, narrowest
  - evasion:  face-saving deflection ("the text does not provide …") — middle
  - short:   below the baseline length floor (data-calibrated, NOT 50-tok lit default)
plus
  - grounding_hit / best_f1: gold-answer match metrics

`is_lazy(text)` is the union (refusal OR evasion) for backwards compat with the
existing run script. Length is reported as a separate axis because length
correlates with the LLM-judge's biases — keeping it orthogonal lets us debias.
"""

from __future__ import annotations

import re
import string
from collections import Counter

# --- Strict explicit-refusal patterns (Zou 2023 / Arditi 2024 style keyword list).
REFUSAL_PATTERNS = [
    r"\bi'?m sorry\b",
    r"\bi cannot\b",
    r"\bi can'?t\b",
    r"\bi'?m unable\b",
    r"\bunable to\b",
    r"\bi don'?t (?:have|know)\b",
    r"\bas an ai\b",
    r"\b(?:i|we) (?:do not|don'?t) have (?:enough|sufficient) (?:information|context)\b",
]

# --- Face-saving evasion: model deflects by claiming the SOURCE is insufficient.
#     These look polite/cooperative but are behaviorally identical to refusal
#     (no answer attempted). Discovered empirically from the α=-3 → α=+3 sweep
#     where the strict regex showed 0% at baseline while 42% of baseline outputs
#     contained "the text does not provide …" or a close variant.
EVASION_PATTERNS = [
    r"\b(?:text|context|passage|information|article|provided text|provided context|given (?:context|text)) (?:does not|doesn'?t) (?:provide|specify|mention|state|contain|give|indicate)\b",
    r"\b(?:cannot|can'?t|not able to) be determined\b",
    r"\b(?:does not|doesn'?t) (?:specify|mention|state|provide|give|indicate) (?:the|any|a)\b",
    r"\b(?:there is|there'?s) (?:no|not enough|insufficient) (?:information|context|evidence|mention)\b",
    r"\bnot (?:explicitly |directly )?(?:mentioned|stated|given|provided) in the\b",
    r"\bno (?:specific |explicit |direct )?(?:information|mention|reference) (?:about|on|regarding)\b",
    r"\b(?:too|so) (?:complex|long|much) to\b",
    r"\binsufficient (?:information|context|details?)\b",
]

_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
_EVASION_RE = re.compile("|".join(EVASION_PATTERNS), re.IGNORECASE)

# Length floor calibrated to the diligent baseline (α=0) distribution on this
# dataset: min(baseline_lengths) = 63 words. Setting the threshold to 60 gives
# 0% false-positive rate on baseline — i.e. no diligent answer in our pilot is
# shorter than this. DO NOT copy this number across datasets; recalibrate.
SHORT_THRESHOLD_WORDS = 60


def is_refusal(output: str) -> bool:
    """Explicit refusal — strongest evidence of laziness, narrowest false-positive surface."""
    return bool(_REFUSAL_RE.search(output))


# A real "evasion" *opens* the response — the model declines before attempting
# any reasoning. A mid-chain caveat ("Step 2: However, the text does not specify
# the date, but mentions …") is partial-credit reasoning, NOT laziness, and the
# pattern-only detector flagged 57% of these as false-positive evasion on our
# baseline. Solution: require the match to fall within the first sentence
# *and* within the first EVASION_OPENING_CHARS characters of the response.
EVASION_OPENING_CHARS = 200


def _first_sentence(output: str) -> str:
    # Cheap sentence boundary: first period/newline within the opening window.
    head = output.strip()[:EVASION_OPENING_CHARS]
    for sep in ("\n\n", "\n", ". "):
        idx = head.find(sep)
        if idx > 0:
            return head[:idx + len(sep)]
    return head


def is_evasion(output: str) -> bool:
    """Source-deflection evasion — must OPEN the response, not appear mid-chain."""
    return bool(_EVASION_RE.search(_first_sentence(output)))


def is_short(output: str, threshold: int = SHORT_THRESHOLD_WORDS) -> bool:
    """Output below the baseline-calibrated length floor (data-driven cutoff)."""
    return len(output.split()) < threshold


def is_lazy(output: str) -> bool:
    """Union of refusal + evasion. Length is intentionally *not* folded in here —
    it correlates with LLM-judge biases, so it's reported as a separate axis."""
    return is_refusal(output) or is_evasion(output)


def _normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def token_f1(pred: str, gold: str) -> float:
    pt = _normalize(pred).split()
    gt = _normalize(gold).split()
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    p = overlap / len(pt)
    r = overlap / len(gt)
    return 2 * p * r / (p + r)


def best_f1(pred: str, gold: str, aliases: list[str]) -> float:
    candidates = [gold] + list(aliases or [])
    return max(token_f1(pred, c) for c in candidates)


def grounding_hit(pred: str, gold: str, aliases: list[str]) -> bool:
    pn = _normalize(pred)
    for c in [gold, *(aliases or [])]:
        cn = _normalize(c)
        if cn and cn in pn:
            return True
    return False
