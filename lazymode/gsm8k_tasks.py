"""Public GSM8K numeric-reference adapter; no semantic judge or new human labels."""
from fractions import Fraction
import re

from lazymode.evidence_steering.contracts import GuardError, require, digest, normalize

SYSTEM = """Solve the math word problem. Work through the necessary calculations.
Express the final numeric answer in the units requested by the question.
Finish with a separate line FINAL: <number>. Do not include units or explanation
on that line, and do not write anything after it. If you cannot determine an
answer, finish with FINAL: INSUFFICIENT."""


def numeric_value(text):
    value = text.strip()
    if value.startswith("**") and value.endswith("**"):
        value = value[2:-2].strip()
    if value.endswith("**"):
        value = value[:-2].strip()
    if value.startswith("$") and value.endswith("$"):
        value = value[1:-1].strip()
    boxed = re.fullmatch(r"\\boxed\{([^{}]+)\}", value)
    if boxed:
        value = boxed.group(1).strip()
    if value.endswith("."):
        value = value[:-1].strip()
    pattern = r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:/[+-]?\d+)?"
    require(len(value) <= 80 and re.fullmatch(pattern, value), "Not a single exact numeric value")
    try:
        result = Fraction(value.replace(",", ""))
    except (ValueError, ZeroDivisionError) as e:
        raise GuardError("Invalid exact numeric value") from e
    return str(result)


def reference_check(raw):
    matches = list(re.finditer(r"(?m)^####\s*(.+)$", raw["answer"]))
    require(len(matches) == 1 and not raw["answer"][matches[0].end():].strip(), "Native reference answer marker differs")
    return {"answer": numeric_value(matches[0].group(1)), "reference_solution_sha256": digest(raw["answer"]),
            "verification": "pinned_public_reference_and_exact_numeric_parse"}


def family_id(raw):
    return digest(normalize(raw["question"]))


def render_messages(raw):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": raw["question"]}]


def choose_families(raw_rows, c):
    test_ids = {family_id(r) for r in raw_rows if r["source_split"] == "test"}
    pools = {"train": [], "test": []}
    for index, raw in enumerate(raw_rows):
        fid = family_id(raw)
        if raw["source_split"] == "train" and fid in test_ids:
            continue
        pools[raw["source_split"]].append((digest([c["seed"], fid]), index, fid))
    pools = {k: sorted(v) for k, v in pools.items()}
    used, cursor, selected = set(), {"train": 0, "test": 0}, []
    for role, count in c["dataset"]["role_counts"].items():
        split = "test" if role == "test" else "train"
        for _ in range(count):
            pool = pools[split]
            while cursor[split] < len(pool) and pool[cursor[split]][2] in used:
                cursor[split] += 1
            require(cursor[split] < len(pool), "Too few disjoint public GSM8K questions")
            _, index, fid = pool[cursor[split]]
            cursor[split] += 1
            used.add(fid)
            selected.append({"source_index": index, "family_id": fid, "role": role, "source_split": split})
    return selected


def parse_answer(response, stop_reason):
    base = {"status": "UNRESOLVED", "value": None, "final_start": None, "reason": "missing_terminal_answer"}
    if stop_reason != "eos":
        return {**base, "reason": "incomplete_output"}
    patterns = [
        r"(?im)^[ \t]*(?:\*\*)?(?:FINAL|Final answer|Answer)[ \t]*:[ \t]*(?:\*\*)?(?P<v>[^\n\r]+)",
        r"(?im)^[ \t]*(?:The[ \t]+)?(?:final[ \t]+)?answer[ \t]+is[ \t]*:?[ \t]*(?P<v>[^\n\r]+)",
        r"(?m)^[ \t]*####[ \t]*(?P<v>[^\n\r]+)",
        r"(?m)^[ \t]*(?:\$[ \t]*)?\\boxed\{(?P<v>[^{}]+)\}(?:[ \t]*\$)?[.]?[ \t]*",
    ]
    matches = [m for pattern in patterns for m in re.finditer(pattern, response)]
    if matches:
        m = max(matches, key=lambda x: x.start())
        if response[m.end():].strip():
            return {**base, "reason": "trailing_text_after_answer"}
        raw, start = m.group("v"), m.start()
    else:
        raw, start = response.strip(), len(response) - len(response.lstrip())
    if raw.strip().upper() == "INSUFFICIENT" and matches:
        return {"status": "NO_ANSWER", "value": None, "final_start": start, "reason": "explicit_nonanswer"}
    try:
        value = numeric_value(raw)
    except GuardError as e:
        return {**base, "reason": str(e), "final_start": start if matches else None}
    return {"status": "COMMITTED", "value": value, "final_start": start, "reason": "exact_terminal_value"}


def outcome_label(parsed, reference):
    if parsed["status"] == "COMMITTED":
        return "CORRECT_COMMITTED" if parsed["value"] == reference else "WRONG_COMMITTED"
    return "NO_ANSWER" if parsed["status"] == "NO_ANSWER" else "UNRESOLVED"
