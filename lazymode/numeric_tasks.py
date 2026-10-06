"""GSM-DC task adapter and exact final-value labels, without a semantic judge."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from fractions import Fraction
import math
import re

from lazymode.evidence_steering.contracts import GuardError, require, digest, normalize

SYSTEM = """Solve the question using the supplied facts. All quantities and ALL calculations
use arithmetic modulo 5: after addition, subtraction or multiplication take the
remainder in {0,1,2,3,4}. Examples: 4+4=3, 3*2=1, and 1-3=3.
Objects with the same name have identical contents. Only the named objects and
relationships exist. When a question asks for a category total, sum the relevant
listed members, multiplying quantities along containment levels where required.
The category inventory names the object types; it supplies no quantities.
Work through the necessary calculations, then finish with a separate line
FINAL: <integer from 0 to 4>
If you cannot determine an answer, finish with FINAL: INSUFFICIENT.
Do not write anything after the final line."""


def expression_value(node, modulus=5, modular_each=True, depth=0):
    require(isinstance(node, dict) and depth < 128, "Malformed/deep reference expression")
    op, children = node.get("op"), node.get("children", [])
    require(isinstance(children, list), "Invalid reference children")
    values = [expression_value(x, modulus, modular_each, depth + 1) for x in children]
    if op == "const":
        if "value" in node:
            require(not values and type(node["value"]) is int, "Invalid reference constant")
            value = node["value"]
        else:
            require(len(values) == 1, "Constant alias needs exactly one child")
            value = values[0]
    elif op in {"add", "sum"}:
        require(op == "sum" or len(values) == 2, "Addition arity differs")
        value = sum(values)
    elif op in {"diff", "mul"}:
        require(len(values) == 2, "Binary operation arity differs")
        value = values[0] - values[1] if op == "diff" else values[0] * values[1]
    else:
        raise GuardError(f"Unknown reference operator {op}")
    return value % modulus if modular_each else value


def reference_check(raw, modulus=5):
    target = str(tuple(raw["problem_info"]["question_index"]))
    tree = raw["expression_relationships"][target]
    value = expression_value(tree, modulus)
    integer_value = expression_value(tree, modulus, modular_each=False) % modulus
    gold = raw["problem_info"]["final_answer"]
    require(type(gold) is int and 0 <= gold < modulus, "Reference outside task domain")
    require(value == integer_value == gold, "Expression and stored reference disagree")
    last = raw["solution_text"][-1].strip()
    match = re.search(r"=\s*(\d+)\s*$", last)
    require(match is not None and int(match.group(1)) == gold, "Solution terminal value differs")
    return {"answer": gold, "expression_sha256": digest(tree), "verification": "two_arithmetic_paths_and_solution_terminal"}


def family_id(raw):
    text = raw["problem_text"]
    require(len(text) >= 2 and isinstance(text[-1], str), "Missing problem/question")
    return digest({"question": normalize(text[-1]), "facts": sorted(normalize(x) for x in text[:-1])})


def render_messages(raw):
    """Do not inspect gold, solution, target graph, noise label or reference tree."""
    categories = defaultdict(list)
    for name, info in raw["node_data"].items():
        index = ast.literal_eval(info["node"])
        require(isinstance(index, tuple) and len(index) == 2 and all(type(x) is int for x in index), "Bad category index")
        categories[index[0]].append((index[1], name))
    inventory = "\n".join(str(raw["ln"][layer]) + ": " + "; ".join(name for _, name in sorted(members))
                          for layer, members in sorted(categories.items()))
    text = "Object-category inventory:\n" + inventory + "\n\nFacts:\n"
    text += "\n".join(x.rstrip(".") + "." for x in raw["problem_text"][:-1])
    text += "\n\nQuestion: " + raw["problem_text"][-1]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def choose_families(raw_rows, c):
    cells = defaultdict(list)
    for index, raw in enumerate(raw_rows):
        if raw["op"] in c["dataset"]["operations"] and raw["condition"] in c["dataset"]["conditions"]:
            fid = family_id(raw)
            cells[(raw["op"], raw["condition"])].append((digest([c["seed"], fid]), index, fid))
    used, selected = set(), []
    for op in c["dataset"]["operations"]:
        for condition in c["dataset"]["conditions"]:
            available = sorted(cells[(op, condition)])
            cursor = 0
            for role, n in c["dataset"]["per_cell"].items():
                for _ in range(n):
                    while cursor < len(available) and available[cursor][2] in used:
                        cursor += 1
                    require(cursor < len(available), f"Insufficient unique families for {op}/{condition}")
                    _, index, fid = available[cursor]
                    cursor += 1
                    used.add(fid)
                    selected.append({"source_index": index, "family_id": fid, "role": role,
                                     "op": op, "condition": condition})
    return selected


def numeric_value(text):
    value = text.strip()
    if value.startswith("**") and value.endswith("**"):
        value = value[2:-2].strip()
    if value.endswith("**"):
        value = value[:-2].strip()  # closing bold around an entire final field
    if value.startswith("$") and value.endswith("$"):
        value = value[1:-1].strip()
    boxed = re.fullmatch(r"\\boxed\{([^{}]+)\}", value)
    if boxed:
        value = boxed.group(1).strip()
    if value.endswith("."):
        value = value[:-1].strip()
    require(len(value) <= 64 and re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+)?", value), "Not a single exact numeric value")
    try:
        f = Fraction(value)
    except (ValueError, ZeroDivisionError) as e:
        raise GuardError("Invalid exact numeric value") from e
    require(f.denominator == 1 and 0 <= f.numerator <= 4, "Value outside canonical modulo-5 answer domain")
    return f.numerator


def parse_answer(response, stop_reason):
    """Gold-blind parse. Failures cannot become wrong answers."""
    base = {"status": "UNRESOLVED", "value": None, "final_start": None, "reason": "missing_terminal_answer"}
    if stop_reason != "eos":
        return {**base, "reason": "incomplete_output"}
    patterns = [
        r"(?im)^[ \t]*(?:\*\*)?(?:FINAL|Final answer|Answer)[ \t]*:[ \t]*(?:\*\*)?(?P<v>[^\n\r]+)",
        r"(?m)^[ \t]*####[ \t]*(?P<v>[^\n\r]+)",
        r"(?im)^[ \t]*(?:The[ \t]+)?final answer is[ \t]*<<(?P<v>[^<>]+)>>[.]?[ \t]*",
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
