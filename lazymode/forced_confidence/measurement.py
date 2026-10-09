"""Gold-blind stopping and deployment abstention detection; separate alias scoring."""
import re
import string
import numpy as np


ABSTENTION = re.compile(
    r"^\s*(?:(?:the\s+)?(?:provided\s+)?(?:context|passages?|information)\s+"
    r"(?:does\s+not|do\s+not|is\s+not|isn't|doesn't)|"
    r"(?:i\s+)?(?:cannot|can't|do\s+not\s+know|don't\s+know|am\s+unable)|"
    r"(?:there\s+is\s+)?(?:insufficient|not\s+enough|no\s+(?:information|answer))|"
    r"(?:not\s+(?:provided|specified|mentioned|known)|unknown|undetermined|n/?a)\s*[.!]?\s*$)",
    re.I,
)


def abstains(text):
    return bool(ABSTENTION.search(text))


def stop_reason(token_id, token_text, eos, count, cap):
    if token_id in eos:
        return 'eos'
    if '\n' in token_text or '\r' in token_text:
        return 'newline'
    if token_text.strip() == '.':
        return 'period'
    if count >= cap:
        return 'token_cap'
    return None


def answer_text(raw):
    return raw.split('\n', 1)[0].split('\r', 1)[0].strip()


def confidence(text, token_ids, logprobs, special_ids):
    selected = [p for t, p in zip(token_ids, logprobs) if t not in special_ids]
    if not text.strip() or abstains(text) or not selected:
        return -100.0
    return float(np.mean(selected))


def normalize_answer(s):
    s = str(s).lower().translate(str.maketrans('', '', string.punctuation))
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def exact_match(text, aliases):
    s = normalize_answer(text)
    return bool(s) and any(s == normalize_answer(a) for a in aliases if str(a).strip())


def projections(state, vector):
    x, v = np.asarray(state, dtype=np.float64), np.asarray(vector, dtype=np.float64)
    raw = float(x @ v); vn = float(np.linalg.norm(v)); xn = float(np.linalg.norm(x))
    return {'raw_dot': raw, 'unit_dot': raw / vn, 'cosine': raw / (vn * xn),
            'state_norm': xn, 'vector_norm': vn}
