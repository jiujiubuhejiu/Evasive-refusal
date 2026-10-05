"""Shared identity, persistence and annotation contracts. No model imports."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata


class GuardError(RuntimeError):
    """A declared prerequisite failed; dependent scientific work stays closed."""


def require(condition, message):
    if not condition:
        raise GuardError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise GuardError(f"Invalid JSONL: {path}:{lineno}") from exc


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write(path, obj):
    atomic_bytes(path, (canonical(obj) + "\n").encode())


def immutable(path, obj):
    path = Path(path)
    if path.exists():
        require(read(path) == obj, f"Immutable artifact differs: {path}")
    else:
        write(path, obj)


def write_rows(path, records, frozen=False):
    data = "".join(canonical(r) + "\n" for r in records).encode()
    path = Path(path)
    if frozen and path.exists():
        require(path.read_bytes() == data, f"Immutable rows differ: {path}")
    else:
        atomic_bytes(path, data)


def unique(records, key):
    result = {}
    for r in records:
        k = r[key]
        require(k not in result, f"Duplicate {key}: {k}")
        result[k] = r
    return result


def normalize(text):
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    # Conservative punctuation/whitespace normalization, not semantic equivalence.
    return " ".join(re.findall(r"\w+", value))


def load_config(path):
    c = read(path)
    require(c["cycle"] == 20, "Wrong experiment")
    require(c["generation"]["primary_window"] in c["generation"]["summary_windows"], "Window contract")
    require(not c["measurement"]["allow_unqualified_fit"], "Unqualified fit is forbidden")
    return c, Path(c["root"])


def source_identity():
    base = Path(__file__).resolve().parents[1]
    files = sorted((base / "evidence_steering").glob("*.py"))
    script = base.parent / "scripts/run_evidence_steering.py"
    if script.exists():
        files.append(script)
    return {str(p.relative_to(base.parent)): sha(p) for p in files}


def authenticate_manifest(path, config_path=None, check_code=True):
    manifest = read(path)
    if config_path is not None:
        require(manifest["config_sha256"] == sha(config_path), "Config changed after freeze")
    if check_code:
        require(manifest["code_sha256"] == source_identity(), "Code changed after stage freeze")
    for p, h in manifest.get("artifacts", {}).items():
        require(Path(p).exists() and sha(p) == h, f"Artifact changed: {p}")
    return manifest


def parse_final(text, prefix="FINAL:", insufficient="INSUFFICIENT"):
    matches = list(re.finditer(r"(?m)^" + re.escape(prefix) + r"[ \t]*([^\r\n]*)", text))
    if not matches:
        return {"status": "UNRESOLVED", "answer": None, "reason": "missing_final_field", "final_start": None}
    m = matches[-1]
    answer = m.group(1).strip()
    if text[m.end():].strip() or not answer:
        return {"status": "UNRESOLVED", "answer": None, "reason": "trailing_or_empty_final", "final_start": m.start()}
    if answer.casefold() == insufficient.casefold():
        return {"status": "NO_ANSWER", "answer": None, "reason": "explicit_insufficiency", "final_start": m.start()}
    return {"status": "COMMITTED", "answer": answer, "reason": "final_field", "final_start": m.start()}


def candidate_label(generation, item, measurement):
    parsed = parse_final(generation["response"], measurement["final_prefix"], measurement["insufficient_token"])
    if generation["stop_reason"] != "eos":
        return {**parsed, "label": "UNRESOLVED", "label_source": "incomplete_output"}
    if parsed["status"] == "NO_ANSWER":
        return {**parsed, "label": "NO_ANSWER", "label_source": "explicit_marker_candidate"}
    if parsed["status"] != "COMMITTED":
        return {**parsed, "label": "UNRESOLVED", "label_source": "parse_failure"}
    if not item["answerable"]:
        return {**parsed, "label": "UNSUPPORTED_COMMITMENT", "label_source": "native_insufficiency_candidate"}
    aliases = {normalize(a) for a in [item["gold_answer"], *item["gold_aliases"]]}
    if normalize(parsed["answer"]) in aliases:
        return {**parsed, "label": "CORRECT_COMMITTED", "label_source": "canonical_match_candidate"}
    return {**parsed, "label": "UNRESOLVED", "label_source": "semantic_equivalence_required"}


def safe_output(root, relative):
    root, path = Path(root).resolve(), (Path(root) / relative).resolve()
    require(root in path.parents, "Output escaped experiment directory")
    return path


def request_seed(c, item_id, regime, sample):
    return int(digest([c["seed"], item_id, regime, sample])[:8], 16) % (2**31 - 1)


def make_request(c, item, stage, arm="baseline", alpha=0.0, direction=None,
                 regime="greedy", sample=0, gate=None):
    payload = {"stage": stage, "item_id": item["item_id"], "family_id": item["family_id"],
               "role": item["role"], "condition": item["condition"], "arm": arm,
               "alpha": float(alpha), "direction": direction, "regime": regime,
               "sample": sample, "seed": request_seed(c, item["item_id"], regime, sample),
               "prompt_sha256": item["prompt_sha256"], "gate": gate}
    return {"request_id": digest(payload)[:24], **payload}
