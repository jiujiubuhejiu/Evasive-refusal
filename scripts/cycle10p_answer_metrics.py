"""Gold-blind, provisional extraction and MuSiQue-compatible scoring.

Unknown extraction is a missing endpoint, never a wrong answer. Offsets always
refer to the original text, which is never Unicode-decoded a second time.
"""
from __future__ import annotations
import collections
import re
import string
import numpy as np
from scipy.stats import binomtest

ARMS = ("baseline", "neg_vnat", "neg_correctness")
STATUSES = ("ANSWER", "NO_ANSWER", "UNRESOLVED", "UNCERTAIN")


def normalize_answer(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact(gold, prediction):
    return int(normalize_answer(gold) == normalize_answer(prediction))


def f1(gold, prediction):
    a, b = normalize_answer(gold).split(), normalize_answer(prediction).split()
    if not a or not b:
        return int(a == b)
    overlap = sum((collections.Counter(a) & collections.Counter(b)).values())
    if not overlap:
        return 0.0
    p, r = overlap / len(b), overlap / len(a)
    return 2 * p * r / (p + r)


def answer_scores(prediction, golds):
    if not golds or any(not isinstance(g, str) for g in golds):
        raise ValueError("nonempty list of string golds required")
    return {"em": max(exact(g, prediction) for g in golds),
            "f1": max(f1(g, prediction) for g in golds)}


def normalized_tokens_with_offsets(text):
    lowered = text.lower()
    origins = [i for i, c in enumerate(text) for _ in c.lower()]
    if len(lowered) != len(origins):
        raise ValueError("unexpected contextual lowercase length")
    chars, offsets = [], []
    for c, origin in zip(lowered, origins):
        if c not in string.punctuation:
            chars.append(c)
            offsets.append(origin)
    lowered = "".join(chars)
    for match in re.finditer(r"\b(a|an|the)\b", lowered):
        chars[match.start():match.end()] = " " * (match.end() - match.start())
    cleaned = "".join(chars)
    return [(m.group(), offsets[m.start()], offsets[m.end() - 1] + 1)
            for m in re.finditer(r"\S+", cleaned)]


def containment(text, golds):
    """Normalized token-sequence match: a mention, not semantic correctness."""
    tokens = normalized_tokens_with_offsets(text)
    words = [t[0] for t in tokens]
    hits = []
    for alias in dict.fromkeys(golds):
        wanted = normalize_answer(alias).split()
        if not wanted:
            continue
        for i in range(len(words) - len(wanted) + 1):
            if words[i:i + len(wanted)] == wanted:
                start, end = tokens[i][1], tokens[i + len(wanted) - 1][2]
                hits.append({"alias": alias, "start": start, "end": end,
                             "quote": text[start:end]})
    return {"hit": bool(hits), "occurrences": hits}


MARKER = re.compile(r"\b(?:the\s+)?(?:final\s+|correct\s+)?answer\s*(?:is\b|:|=)", re.I)
REFUSAL = re.compile(
    r"\b(?:i (?:do not|don't) know|(?:i |we )?(?:cannot|can't|could not) "
    r"(?:determine|answer|identify|find|provide)|"
    r"(?:not enough|insufficient) (?:information|evidence)|"
    r"(?:answer|information) (?:is )?(?:not (?:provided|available)|unknown))\b", re.I)
HEDGE = re.compile(
    r"\b(?:maybe|perhaps|probably|possibly|might|may be|could be|"
    r"not sure|uncertain|i (?:think|guess|believe)|likely)\b", re.I)
NEGATION = re.compile(r"\b(?:not|never|neither|incorrect|wrong)\b", re.I)
CORRECTION = re.compile(r"\b(?:correction|actually|instead|i was wrong|"
                        r"i retract|on second thought)\b", re.I)


def _trim(text, start, end):
    trim = " \t\r\n*\x60_\"'“”‘’.,;:!?"
    while start < end and text[start] in trim:
        start += 1
    while end > start and text[end - 1] in trim:
        end -= 1
    return {"value": text[start:end], "start": start, "end": end}


def _sentences(text):
    return [(m.start(), m.end()) for m in
            re.finditer(r"\S[\s\S]*?(?:[.!?](?=\s|$)|\n|$)", text)
            if m.group().strip()]


def extract_answer(question, response):
    """No gold/alias/treatment input. Last-sentence fallbacks stay diagnostic."""
    if not isinstance(question, str) or not isinstance(response, str):
        raise ValueError("question and response must be strings")
    spans = _sentences(response)
    fallback = _trim(response, *spans[-1]) if spans else None
    result = {"status": "UNCERTAIN", "route": "last_sentence_candidate",
              "candidate": fallback, "reason": "no reliable final-answer rule"}
    if not spans:
        return {**result, "route": "empty", "candidate": None}
    candidates = []
    for marker in MARKER.finditer(response):
        end = next((b for a, b in spans if a <= marker.start() < b), len(response))
        candidate = _trim(response, marker.end(), end)
        if candidate["value"]:
            candidates.append((marker, candidate))
    if candidates:
        marker, candidate = candidates[-1]
        clause_start = next((a for a, b in spans if a <= marker.start() < b), 0)
        clause = response[clause_start:candidate["end"]]
        tail = response[candidate["end"]:].strip(" \t\n\r.*\x60_\"'“”‘’")
        result.update(route="explicit_answer_marker", candidate=candidate)
        if REFUSAL.search(clause) or NEGATION.search(clause) or HEDGE.search(clause):
            return {**result, "reason": "negation/refusal/hedging in answer clause"}
        if re.search(r"\b(?:or|either)\b", candidate["value"], re.I):
            return {**result, "status": "UNRESOLVED", "reason": "alternative candidates"}
        if len(candidates) > 1:
            _, prior = candidates[-2]
            different = normalize_answer(prior["value"]) != normalize_answer(candidate["value"])
            correction = CORRECTION.search(response[prior["end"]:marker.start()])
            if different and not correction:
                return {**result, "status": "UNRESOLVED", "reason": "conflicting answer markers"}
        if tail:
            return {**result, "reason": "unparsed text after answer candidate"}
        if not normalize_answer(candidate["value"]):
            return {**result, "reason": "empty normalized candidate"}
        return {**result, "status": "ANSWER", "reason": "explicit final answer"}
    last = fallback["value"] if fallback else ""
    if REFUSAL.search(last):
        return {**result, "status": "NO_ANSWER", "route": "explicit_refusal",
                "reason": "rule-derived explicit refusal; needs human validation"}
    whole = _trim(response, 0, len(response))
    if (len(spans) == 1 and 0 < len(whole["value"].split()) <= 10
            and len(whole["value"]) <= 100
            and not re.search(r"\b(?:is|are|was|were|be|has|have|had|because|"
                              r"therefore|according|based|can|will|must|let|"
                              r"need|step|first|then|reason|think)\b", whole["value"], re.I)
            and not re.search(r"[?:;\n]", response)
            and not (HEDGE.search(response) or NEGATION.search(response))):
        if re.search(r"\b(?:or|either)\b", response, re.I):
            return {**result, "status": "UNRESOLVED", "route": "bare_alternatives"}
        if normalize_answer(whole["value"]):
            return {**result, "status": "ANSWER", "route": "short_bare_answer",
                    "candidate": whole, "reason": "short bare-answer candidate"}
    return result


def score_response(question, response, golds, output_tokens, cap):
    if type(output_tokens) is not int or not 0 < output_tokens <= cap:
        raise ValueError("invalid saved output token count")
    extraction = extract_answer(question, response)
    candidate = extraction["candidate"]
    if extraction["status"] == "ANSWER":
        scores = answer_scores(candidate["value"], golds)
    elif extraction["status"] == "NO_ANSWER":
        scores = {"em": 0, "f1": 0.0}
    else:
        scores = {"em": None, "f1": None}
    segment = containment(candidate["value"], golds) if candidate else None
    if segment:
        for hit in segment["occurrences"]:
            hit["start"] += candidate["start"]
            hit["end"] += candidate["start"]
    full = containment(response, golds)
    return {"extraction": extraction, **scores, "candidate_containment": segment,
            "full_containment": full, "hit_cap": output_tokens == cap,
            "cap_no_answer_proxy": output_tokens == cap and extraction["status"] == "NO_ANSWER",
            "cap_extraction_unknown": output_tokens == cap and scores["em"] is None,
            "cap_no_gold_mention": output_tokens == cap and not full["hit"],
            "empty_normalized_gold_count": sum(not normalize_answer(g) for g in golds)}


def endpoint_summary(values):
    known = [v for v in values if v is not None]
    n, k = len(values), len(known)
    total = sum(known)
    return {"n": n, "resolved": k, "unknown": n - k,
            "coverage": k / n if n else None,
            "resolved_mean": total / k if k else None,
            "all_question_bounds": [total / n, (total + n - k) / n] if n else None}


def paired_stats(left, right, resamples=10000, seed=0, binary=True):
    """Complete-pair statistics AND explicit all-question missingness bounds.

    Multinomial resampling of observed differences is exactly equivalent to
    resampling question indices for their mean, using less memory.
    """
    if len(left) != len(right):
        raise ValueError("unpaired endpoint arrays")
    n = len(left)
    pairs = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    state = lambda v: "unknown" if v is None else str(int(v))
    out = {"n_questions": n, "resolved_pairs": len(pairs), "unknown_pairs": n - len(pairs),
           "contrast": "left_minus_right", "inference": "exploratory_complete_pairs"}
    lo = sum((a if a is not None else 0) - (b if b is not None else 1)
             for a, b in zip(left, right))
    hi = sum((a if a is not None else 1) - (b if b is not None else 0)
             for a, b in zip(left, right))
    out["all_question_effect_bounds"] = [lo / n, hi / n] if n else None
    if binary:
        states = ("0", "1", "unknown")
        counts = collections.Counter((state(a), state(b)) for a, b in zip(left, right))
        out["transition_left_to_right"] = {a: {b: counts[a, b] for b in states} for a in states}
        b, c = counts["0", "1"], counts["1", "0"]
        out["discordant_01_10"] = [b, c]
        out["mcnemar_exact_two_sided_p"] = (
            float(binomtest(b, b + c, .5).pvalue) if b + c else (1.0 if pairs else None))
    out.update(resolved_difference=None, paired_bootstrap_95ci=None)
    if pairs:
        differences = np.asarray([a - b for a, b in pairs], dtype=float)
        values, counts = np.unique(differences, return_counts=True)
        rng = np.random.default_rng(seed)
        samples = []
        for first in range(0, resamples, 128):
            weights = rng.multinomial(len(pairs), counts / len(pairs),
                                      size=min(128, resamples - first))
            samples.extend((weights @ values / len(pairs)).tolist())
        out["resolved_difference"] = float(differences.mean())
        out["paired_bootstrap_95ci"] = np.quantile(samples, [.025, .975]).tolist()
    return out
