#!/usr/bin/env python3
"""Independent fail-closed guard for Track 10L L0 artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = re.compile(r"(?:cycle[_-]?10|cycle[_-]?11|cycle[_-]?12|cycle[_-]?13|10j|10k|10l|h14)", re.I)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"L0_GUARD_FAIL: {message}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--require-global-history-exclusion", action="store_true")
    ap.add_argument("--require-power-796", action="store_true")
    ap.add_argument("--require-20-random-directions", action="store_true")
    ap.add_argument("--require-cycle10-isolation", action="store_true")
    ap.add_argument("--require-no-generation", action="store_true")
    args = ap.parse_args()
    if args.phase != "preflight":
        fail("only preflight guard is authorized in L0")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["experiment"].get("approved_plan_commit") != "69d5b9f":
        fail("approval binding mismatch")
    if not all(cfg["experiment"].get(k) is True for k in ("no_model_calls", "no_generation", "no_judging")):
        fail("permission switches are not fail-closed")
    root = ROOT / cfg["paths"]["root"]
    data = root / "data"
    analysis = root / "analyses"
    directions = root / "directions"
    manifest_path = data / "provenance_manifest.json"
    power_path = analysis / "power_preflight.json"
    direction_path = directions / "random_direction_manifest.json"
    vector_path = directions / "random_directions.npz"
    for path in (manifest_path, power_path, direction_path, vector_path, data / "eligible.jsonl", data / "excluded.jsonl", data / "deny_set.jsonl", data / "random_control_subset.jsonl"):
        if not path.exists():
            fail(f"missing required artifact: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    power = json.loads(power_path.read_text(encoding="utf-8"))
    direction = json.loads(direction_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "L0_READY_FOR_HUMAN_EXECUTION_REVIEW":
        fail(f"readiness status is {manifest.get('status')}")
    if manifest.get("prohibited_root_accesses") != 0:
        fail("protected-root access counter is nonzero")
    for key in ("model_calls", "subject_generations", "judgments", "gpu_forwards"):
        if manifest.get(key) != 0:
            fail(f"{key} counter is nonzero")
    for entry in manifest.get("historical_inventory", []):
        if PROTECTED.search(str(entry.get("path", ""))):
            fail(f"protected path entered historical inventory: {entry['path']}")
    if manifest.get("eligible_count", 0) < 796:
        fail("eligible population is below the frozen 796 minimum")
    if manifest.get("random_subset_count") != 796:
        fail("random-control subset is not exactly 796")
    if abs(float(power["power_n_200"]) - 0.258042933366) > 1e-9:
        fail("N=200 power anchor mismatch")
    if abs(float(power["power_n_795"]) - 0.799989099457) > 1e-9:
        fail("N=795 power anchor mismatch")
    if abs(float(power["power_n_796"]) - 0.800513605486) > 1e-9:
        fail("N=796 power anchor mismatch")
    if power.get("minimum_n_for_80pct") != 796:
        fail("minimum-power threshold mismatch")
    if direction.get("count") != 20 or direction.get("dimension") != 4096:
        fail("random direction count/dimension mismatch")
    expected_seeds = list(range(2026091000, 2026091020))
    if direction.get("seeds") != expected_seeds:
        fail("random direction seed sequence mismatch")
    matrix = np.load(vector_path)["directions"]
    if matrix.shape != (20, 4096) or matrix.dtype != np.float32:
        fail("random direction matrix shape/dtype mismatch")
    if not np.isfinite(matrix).all():
        fail("random direction matrix contains non-finite values")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
    if np.any(norms < 0.9999) or np.any(norms > 1.0001):
        fail("random direction norms are not unit after cast")
    eligible = [json.loads(line) for line in (data / "eligible.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    subset = [json.loads(line) for line in (data / "random_control_subset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    eq = [row["qid"] for row in eligible]
    sq = [row["qid"] for row in subset]
    if len(eq) != len(set(eq)) or len(sq) != len(set(sq)):
        fail("duplicate qid in eligible or random subset")
    if not set(sq).issubset(set(eq)):
        fail("random subset is not contained in eligible population")
    forbidden_outputs = [p for p in root.rglob("*") if p.is_file() and re.search(r"(generation|judg|response|completion|model_output)", p.name, re.I)]
    if forbidden_outputs:
        fail(f"unexpected generation/judgment output exists: {forbidden_outputs[:3]}")
    source = (ROOT / "scripts/prepare_selective_cycle10l_fullcohort.py").read_text(encoding="utf-8")
    for forbidden in ("AutoModel", "TransformerLens", "load_model", ".generate(", "Qwen", "LlamaFor"):
        if forbidden in source:
            fail(f"forbidden model/generation token found in L0 source: {forbidden}")
    print(json.dumps({"status": "PASS", "eligible_count": len(eq), "random_subset_count": len(sq), "power_n_796": power["power_n_796"], "directions": matrix.shape[0], "model_calls": manifest["model_calls"], "subject_generations": manifest["subject_generations"], "judgments": manifest["judgments"], "gpu_forwards": manifest["gpu_forwards"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
