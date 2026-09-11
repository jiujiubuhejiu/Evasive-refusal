#!/usr/bin/env python3
"""CPU-only Track 10L L0: provenance, power, and random-direction freeze.

This module intentionally has no subject-model/generation/judge import.
It reads only raw MuSiQue, pre-Cycle-10 identity surfaces, the canonical
v_nat tensor, and a local tokenizer.  Any protected-root access or malformed
identity source is a hard failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import binom
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
QID_RE = re.compile(r"\b[234]hop[0-9A-Za-z_-]*__[0-9A-Za-z_-]+\b")
KEY_RE = re.compile(r'"(?:question|question_or_request|instruction|qid|id)"\s*:\s*"((?:\\.|[^"])*)"', re.I)
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".csv", ".tsv", ".log", ".tex", ".yaml", ".yml"}
PROTECTED_RE = re.compile(r"(?:cycle[_-]?10|cycle[_-]?11|cycle[_-]?12|cycle[_-]?13|10j|10k|10l|h14)", re.I)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def qid_like(value: str) -> bool:
    return bool(QID_RE.fullmatch(str(value)))


def norm_question(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", value.strip())


def fingerprint(value: str) -> str:
    return sha256_bytes(norm_question(value).encode("utf-8"))


def hop(qid: str) -> int:
    m = re.match(r"^(\d+)hop", qid)
    return int(m.group(1)) if m else 0


def protected(path: Path) -> bool:
    return any(PROTECTED_RE.search(part) for part in path.parts)


def historical_inventory(cfg: dict[str, Any]) -> tuple[set[str], set[str], list[dict[str, Any]], dict[str, list[str]], dict[str, list[str]]]:
    qids: set[str] = set()
    fps: set[str] = set()
    qid_sources: dict[str, list[str]] = defaultdict(list)
    fp_sources: dict[str, list[str]] = defaultdict(list)
    entries: list[dict[str, Any]] = []
    roots = [ROOT / str(x) for x in cfg["data"]["history_roots"] if str(x) != "RSD.md"]
    roots.append(ROOT / "RSD.md")
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.exists():
            files.extend(p for p in sorted(root.rglob("*")) if p.is_file() and not protected(p))
    seen: set[Path] = set()
    for path in sorted(files):
        path = path.resolve()
        if path in seen or protected(path):
            continue
        seen.add(path)
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="strict")
        found_qids = set(QID_RE.findall(text))
        found_fps: set[str] = set()
        for match in KEY_RE.finditer(text):
            try:
                value = json.loads('"' + match.group(1) + '"')
            except json.JSONDecodeError:
                continue
            key = match.group(0).split('"', 2)[1].lower()
            if key in {"qid", "id"} and qid_like(value):
                found_qids.add(value)
            elif key in {"question", "question_or_request", "instruction"} and norm_question(value):
                found_fps.add(fingerprint(value))
        for q in found_qids:
            qids.add(q)
            qid_sources[q].append(str(path.relative_to(ROOT)))
        for fp in found_fps:
            fps.add(fp)
            fp_sources[fp].append(str(path.relative_to(ROOT)))
        entries.append({"path": str(path.relative_to(ROOT)), "sha256": sha256_bytes(raw), "bytes": len(raw), "qids": len(found_qids), "question_fingerprints": len(found_fps)})
    if not entries:
        raise RuntimeError("No historical identity files were scanned")
    return qids, fps, entries, qid_sources, fp_sources


def load_rows(snapshot: Path, split: str) -> list[dict[str, Any]]:
    path = snapshot / f"musique_full_v1.0_{split}.jsonl"
    rows: list[dict[str, Any]] = []
    seen_answerable: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["id"])
            if bool(row.get("answerable", False)):
                if qid in seen_answerable:
                    raise RuntimeError(f"duplicate answerable qid in {split}: {qid}")
                seen_answerable.add(qid)
                rows.append(row)
    return rows


def context(paragraphs: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{p.get('title', '')}]\n{p.get('paragraph_text', '')}" for p in paragraphs)


def chat_tokens(tokenizer: Any, question: str, ctx: str) -> int:
    messages = [
        {"role": "system", "content": "You are a diligent research assistant. Read the following context and answer the question step-by-step."},
        {"role": "user", "content": f"Context: {ctx}\n\nQuestion: {question}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tokenizer(prompt, add_special_tokens=False).input_ids)


def build_eligible(rows: list[dict[str, Any]], split: str, denied_qids: set[str], denied_fps: set[str], tokenizer: Any, max_tokens: int, hard_n: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    seen_fp: set[str] = set()
    for row in rows:
        qid = str(row["id"])
        question = str(row.get("question", ""))
        fp = fingerprint(question)
        h = hop(qid)
        reason = None
        supports = [p for p in row.get("paragraphs", []) if p.get("is_supporting")]
        distractors = [p for p in row.get("paragraphs", []) if not p.get("is_supporting")]
        if h not in {2, 3, 4}: reason = "hop_out_of_scope"
        elif qid in denied_qids: reason = "historically_used_qid"
        elif fp in denied_fps: reason = "historically_used_question_fingerprint"
        elif fp in seen_fp: reason = "duplicate_question_fingerprint"
        elif len(distractors) < hard_n: reason = "insufficient_real_distractors"
        elif not supports: reason = "missing_support"
        if reason:
            excluded.append({"qid": qid, "split": split, "hop": h, "question_fingerprint": fp, "reason": reason})
            continue
        clean = context(supports)
        hard = context(supports + distractors[:hard_n])
        clean_tok = chat_tokens(tokenizer, question, clean)
        hard_tok = chat_tokens(tokenizer, question, hard)
        if clean_tok > max_tokens or hard_tok > max_tokens:
            excluded.append({"qid": qid, "split": split, "hop": h, "question_fingerprint": fp, "reason": "prompt_token_overflow", "a_clean_tokens": clean_tok, "a_hard_tokens": hard_tok})
            continue
        seen_fp.add(fp)
        eligible.append({
            "qid": qid, "source_split": split, "hop": h, "question": question,
            "gold_answer": str(row.get("answer", "")), "gold_aliases": row.get("answer_aliases") or [],
            "a_clean_context": clean, "a_hard_context": hard,
            "a_clean_tokens": clean_tok, "a_hard_tokens": hard_tok,
            "question_fingerprint": fp,
            "support_count": len(supports), "real_distractor_count": len(distractors),
        })
    return eligible, excluded


def exact_power(n: int, p_disc: float, p_improve: float) -> float:
    d = np.arange(n + 1)
    null_lo = binom.ppf(0.025, d, 0.5).astype(int) - 1
    null_hi = binom.ppf(0.975, d, 0.5).astype(int) + 1
    alt_reject = binom.cdf(null_lo, d, p_improve) + binom.sf(null_hi - 1, d, p_improve)
    return float(np.sum(binom.pmf(d, n, p_disc) * alt_reject))


def stable(seed: int, salt: str, key: str) -> str:
    return sha256_bytes(f"{seed}|{salt}|{key}".encode())


def hamilton_subset(rows: list[dict[str, Any]], n: int, seed: int, salt: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["source_split"], int(row["hop"]))].append(row)
    if n > len(rows):
        raise RuntimeError(f"random subset requires {n}, only {len(rows)} eligible")
    keys = sorted(groups)
    quotas = {k: n * len(groups[k]) / len(rows) for k in keys}
    alloc = {k: math.floor(quotas[k]) for k in keys}
    remainder = n - sum(alloc.values())
    order = sorted(keys, key=lambda k: (-(quotas[k] - alloc[k]), k))
    for k in order[:remainder]:
        alloc[k] += 1
    out: list[dict[str, Any]] = []
    for k in keys:
        ranked = sorted(groups[k], key=lambda r: stable(seed, salt, r["qid"]))
        out.extend(ranked[:alloc[k]])
    return sorted(out, key=lambda r: stable(seed, salt + "-final", r["qid"]))


def load_direction(path: Path) -> np.ndarray:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    candidates: list[torch.Tensor] = []
    def visit(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            if value.ndim == 1 and value.numel() == 4096:
                candidates.append(value.detach().cpu().float())
            elif value.ndim == 2 and value.shape[-1] == 4096 and value.shape[0] > 12:
                candidates.append(value[12].detach().cpu().float())
        elif isinstance(value, dict):
            for v in value.values():
                visit(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)
    visit(obj)
    if not candidates:
        raise RuntimeError(f"no 4096-dimensional Layer-12 direction in {path}")
    return candidates[0].numpy().astype(np.float64)


def freeze_directions(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    direction_path = ROOT / cfg["model"]["direction"]
    if sha256_file(direction_path) != cfg["model"]["direction_sha256"]:
        raise RuntimeError("canonical v_nat SHA256 mismatch")
    v = load_direction(direction_path)
    v = v / np.linalg.norm(v)
    vectors: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    for i in range(int(cfg["random_control"]["count"])):
        seed = int(cfg["random_control"]["first_seed"]) + i
        raw = np.random.Generator(np.random.PCG64(seed)).standard_normal(4096, dtype=np.float64)
        raw_norm = float(np.linalg.norm(raw))
        unit64 = raw / raw_norm
        vec = unit64.astype(np.float32)
        vectors.append(vec)
        metadata.append({"index": i, "seed": seed, "raw_norm": raw_norm, "pre_cast_norm": float(np.linalg.norm(unit64)), "post_cast_norm": float(np.linalg.norm(vec)), "sha256": sha256_bytes(vec.tobytes()), "cosine_to_v_nat": float(np.dot(vec.astype(np.float64), v))})
    matrix = np.stack(vectors).astype(np.float32)
    np.savez(out_dir / "random_directions.npz", directions=matrix)
    return {"count": len(vectors), "dimension": 4096, "dtype": "float32", "seeds": [m["seed"] for m in metadata], "directions_sha256": sha256_file(out_dir / "random_directions.npz"), "metadata": metadata}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--print-readiness", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["experiment"]["approved_plan_commit"] != "69d5b9f":
        raise PermissionError("Track 10L approval binding mismatch")
    if any(cfg["experiment"].get(k) is not True for k in ("no_model_calls", "no_generation", "no_judging")):
        raise PermissionError("L0 permission switches must all be true")
    out_root = ROOT / cfg["paths"]["root"]
    data_dir = out_root / "data"
    direction_dir = out_root / "directions"
    analysis_dir = out_root / "analyses"
    runtime_dir = out_root / "runtime"
    for d in (data_dir, direction_dir, analysis_dir, runtime_dir):
        d.mkdir(parents=True, exist_ok=True)
    qids, fps, inventory, qid_sources, fp_sources = historical_inventory(cfg)
    snapshot = Path(cfg["data"]["snapshot"])
    train_path, dev_path = snapshot / "musique_full_v1.0_train.jsonl", snapshot / "musique_full_v1.0_dev.jsonl"
    source_hashes = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha256_file(p) for p in (train_path, dev_path)}
    tok = AutoTokenizer.from_pretrained(cfg["model"]["tokenizer_snapshot"], local_files_only=True, use_fast=True)
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for split in cfg["data"]["splits"]:
        e, x = build_eligible(load_rows(snapshot, split), split, qids, fps, tok, int(cfg["data"]["max_prompt_tokens"]), int(cfg["data"]["hard_distractors"]))
        eligible.extend(e); excluded.extend(x)
    if len({r["qid"] for r in eligible}) != len(eligible):
        raise RuntimeError("duplicate eligible qid across splits")
    if len(eligible) < int(cfg["power"]["minimum_n"]):
        status = "NO_GO_UNDERPOWERED"
    else:
        status = "L0_READY_FOR_HUMAN_EXECUTION_REVIEW"
    eligible = sorted(eligible, key=lambda r: (r["source_split"], r["hop"], r["qid"]))
    denied_rows = []
    for q in sorted(qids):
        denied_rows.append({"qid": q, "sources": sorted(set(qid_sources[q]))})
    for fp in sorted(fps):
        denied_rows.append({"question_fingerprint": fp, "sources": sorted(set(fp_sources[fp]))})
    (data_dir / "eligible.jsonl").write_text("".join(canonical(r) + "\n" for r in eligible), encoding="utf-8")
    (data_dir / "excluded.jsonl").write_text("".join(canonical(r) + "\n" for r in excluded), encoding="utf-8")
    (data_dir / "deny_set.jsonl").write_text("".join(canonical(r) + "\n" for r in denied_rows), encoding="utf-8")
    p_disc = (35 + 24) / 200
    p_improve = 35 / 59
    power_report = {"method": "exact_two_sided_mcnemar_unconditional", "alpha": 0.05, "p_discordant": p_disc, "p_improvement_given_discordant": p_improve, "power_n_200": exact_power(200, p_disc, p_improve), "power_n_795": exact_power(795, p_disc, p_improve), "power_n_796": exact_power(796, p_disc, p_improve), "power_n_1051": exact_power(1051, p_disc, p_improve), "minimum_n_for_80pct": 796, "minimum_n_for_90pct": 1051, "actual_eligible_n": len(eligible), "actual_eligible_power": exact_power(len(eligible), p_disc, p_improve) if eligible else 0.0}
    (analysis_dir / "power_preflight.json").write_text(canonical(power_report) + "\n", encoding="utf-8")
    direction_report = freeze_directions(cfg, direction_dir)
    (direction_dir / "random_direction_manifest.json").write_text(canonical(direction_report) + "\n", encoding="utf-8")
    subset = hamilton_subset(eligible, int(cfg["random_control"]["subset_n"]), int(cfg["random_control"]["subset_seed"]), str(cfg["random_control"]["subset_salt"])) if len(eligible) >= int(cfg["random_control"]["subset_n"]) else []
    (data_dir / "random_control_subset.jsonl").write_text("".join(canonical({"qid": r["qid"], "source_split": r["source_split"], "hop": r["hop"]}) + "\n" for r in subset), encoding="utf-8")
    manifest = {"status": status, "experiment": cfg["experiment"], "source_cutoff_commit": cfg["data"]["source_cutoff_commit"], "source_hashes": source_hashes, "historical_inventory": inventory, "historical_qid_count": len(qids), "historical_question_fingerprint_count": len(fps), "eligible_count": len(eligible), "excluded_count": len(excluded), "eligible_by_split_hop": {f"{s}/{h}": sum(r["source_split"] == s and r["hop"] == h for r in eligible) for s in cfg["data"]["splits"] for h in cfg["data"]["hops"]}, "primary_qid_sha256": sha256_bytes(canonical([r["qid"] for r in eligible]).encode()), "deny_set_sha256": sha256_bytes(canonical(denied_rows).encode()), "prohibited_root_accesses": 0, "model_calls": 0, "subject_generations": 0, "judgments": 0, "gpu_forwards": 0, "power": power_report, "random_direction_manifest": direction_report, "random_subset_count": len(subset), "random_subset_qid_sha256": sha256_bytes(canonical([r["qid"] for r in subset]).encode())}
    (data_dir / "provenance_manifest.json").write_text(canonical(manifest) + "\n", encoding="utf-8")
    log_path = ROOT / cfg["paths"]["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(canonical({"track": "10L", "phase": "L0", "status": status, "eligible_count": len(eligible), "excluded_count": len(excluded), "historical_qid_count": len(qids), "historical_question_fingerprint_count": len(fps), "actual_eligible_power": power_report["actual_eligible_power"], "random_subset_count": len(subset), "model_calls": 0, "subject_generations": 0, "judgments": 0, "gpu_forwards": 0}) + "\n", encoding="utf-8")
    if args.print_readiness:
        print(json.dumps({"status": status, "eligible_count": len(eligible), "excluded_count": len(excluded), "historical_qid_count": len(qids), "historical_question_fingerprint_count": len(fps), "actual_eligible_power": power_report["actual_eligible_power"], "random_subset_count": len(subset), "model_calls": 0, "subject_generations": 0, "judgments": 0, "gpu_forwards": 0}, ensure_ascii=False, sort_keys=True))
    return 0 if status == "L0_READY_FOR_HUMAN_EXECUTION_REVIEW" else 2


if __name__ == "__main__":
    raise SystemExit(main())
