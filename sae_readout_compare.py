"""Compare SER direction and frozen nine-feature SAE scores on the same 800 rows.

CPU-only cached analysis; no model calls, SAE encoding or probe fitting.
Usage: python sae_readout_compare.py --root . --out outputs/figures
Relative --out paths resolve under --root.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def is_ser(label):
    label = str(label).upper()
    if label not in {"LAZY", "SER", "DILIGENT"}:
        raise ValueError(f"Unknown behavioral label: {label!r}")
    return label in {"LAZY", "SER"}


def auroc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def row_key(row):
    k = row["k"]
    if isinstance(k, bool) or str(k) not in {"0", "1", "2", "4"}:
        raise ValueError(f"Unexpected distractor condition: {k!r}")
    return str(row["qid"]), int(k)


def join_scores(sae_rows, bundle_rows, cos_nat):
    pos_of = {}
    for i, row in enumerate(bundle_rows):
        key = row_key(row)
        if key in pos_of:
            raise ValueError(f"Duplicate bundle row: {key}")
        pos_of[key] = i
    seen = set()
    qids, y, s_sae, s_ser = [], [], [], []
    for row in sae_rows:
        key = row_key(row)
        if key in seen:
            raise ValueError(f"Duplicate SAE row: {key}")
        seen.add(key)
        if key not in pos_of:
            raise ValueError(f"Missing residual for SAE row: {key}")
        source = bundle_rows[pos_of[key]]
        if int(row["hop"]) != int(source["hop"]):
            raise ValueError(f"Hop mismatch: {key}")
        qids.append(key[0])
        y.append(int(is_ser(row["label"])))
        s_sae.append(float(row["score"]))
        s_ser.append(float(cos_nat[pos_of[key]]))
    if seen != set(pos_of):
        raise ValueError("Bundle and SAE report have different condition inventories")
    arrays = tuple(np.asarray(x) for x in (y, s_sae, s_ser))
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Labels and both score arrays must be finite")
    return qids, *arrays


def paired_bootstrap(qids, y, s_ser, s_sae, n_boot, seed):
    by_q = defaultdict(list)
    for i, q in enumerate(qids):
        by_q[q].append(i)
    q_list = sorted(by_q)
    rng = np.random.default_rng(seed)
    boot_ser, boot_sae = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, len(q_list), len(q_list))
        idx = np.concatenate([by_q[q_list[j]] for j in draw])
        a, b = auroc(s_ser[idx], y[idx]), auroc(s_sae[idx], y[idx])
        if np.isfinite(a) and np.isfinite(b):
            boot_ser.append(a)
            boot_sae.append(b)
    if len(boot_ser) < 0.99 * n_boot:
        raise ValueError("Fewer than 99% of paired bootstrap draws contain both classes")
    a, b = np.asarray(boot_ser), np.asarray(boot_sae)
    return a, b, a - b


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    ap.add_argument("--bundle", default="outputs/load_modulation_finedose_n200_resid.pt")
    ap.add_argument("--sae", default="outputs/fast_l12_refusal_independent.json")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--nat-key", default="nat")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260726)
    args = ap.parse_args()
    import torch

    root = args.root.resolve()
    out_dir = args.out if args.out.is_absolute() else root / args.out
    sae_path, bundle_path = root / args.sae, root / args.bundle
    sae = json.loads(sae_path.read_text())
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if bundle["resid"].ndim != 3 or bundle["resid"].shape[1] != len(bundle["rows"]):
        raise ValueError("Residual shape must match bundle row inventory")
    if not 0 <= args.layer < bundle["resid"].shape[0] or args.n_boot < 1:
        raise ValueError("Invalid layer or bootstrap count")
    resid = to_np(bundle["resid"][args.layer])
    dot = to_np(bundle["projections"][args.nat_key]["dot"][args.layer])
    norms = np.linalg.norm(resid, axis=-1)
    if not np.isfinite(norms).all() or (norms <= 0).any() or dot.shape != norms.shape:
        raise ValueError("Invalid residual norms/projection shape")
    qids, y, s_sae, s_ser = join_scores(sae["rows"], bundle["rows"], dot / norms)
    grid = defaultdict(set)
    hops = {}
    for row in sae["rows"]:
        qid, k = row_key(row)
        grid[qid].add(k)
        if qid in hops and hops[qid] != int(row["hop"]):
            raise ValueError(f"Hop changes within question: {qid}")
        hops[qid] = int(row["hop"])
    hop_counts = dict(sorted(Counter(hops.values()).items()))
    if len(y) != 800 or len(grid) != 200 or int(y.sum()) != 228:
        raise ValueError("Expected the fixed 800-condition/200-question/228-SER cohort")
    if any(ks != {0, 1, 2, 4} for ks in grid.values()) or hop_counts != {2: 67, 3: 67, 4: 66}:
        raise ValueError("Question grid or hop composition differs from the fixed cohort")
    point_sae, point_ser = auroc(s_sae, y), auroc(s_ser, y)
    if not np.isclose(point_sae, sae["primary_metric"]["roc_auc"], atol=1e-12, rtol=0):
        raise ValueError("SAE row scores do not reproduce their historical AUROC")
    print(f"joined rows {len(y)}  missing 0  SER labels {int(y.sum())}", flush=True)
    boot_ser, boot_sae, boot_diff = paired_bootstrap(qids, y, s_ser, s_sae, args.n_boot, args.seed)
    ci = lambda values: np.percentile(values, [2.5, 97.5]).tolist()
    out_dir.mkdir(parents=True, exist_ok=True)
    boot_path = out_dir / "sae_readout_compare_bootstrap.npz"
    np.savez_compressed(boot_path, ser=boot_ser, sae=boot_sae, difference=boot_diff)
    out = {
        "cohort": {"rows": len(y), "questions": len(grid), "ser": int(y.sum()),
                   "diligent": int(len(y) - y.sum()), "missing_rows": 0, "questions_by_hop": hop_counts},
        "layer": args.layer,
        "ser_direction": {"auroc": point_ser, "ci95": ci(boot_ser)},
        "sae_nine_feature": {"auroc": point_sae, "ci95": ci(boot_sae),
                             "reported_auroc": sae["primary_metric"]["roc_auc"]},
        "difference_ser_minus_sae": {"point": point_ser - point_sae, "ci95": ci(boot_diff)},
        "bootstrap": {"n_requested": args.n_boot, "n_valid": len(boot_diff), "seed": args.seed,
                      "unit": "question", "paired": True, "interval": "percentile 2.5/97.5", "stratified": False},
        "provenance": {"inputs_sha256": {str(args.sae): sha256(sae_path), str(args.bundle): sha256(bundle_path)},
                       "script_sha256": sha256(__file__), "bootstrap_sha256": sha256(boot_path),
                       "bootstrap_file": boot_path.name, "nat_key": args.nat_key,
                       "note": "Frozen scores on identical rows/labels; all four conditions follow each resampled question. No refitting or new labels."},
    }
    path = out_dir / "sae_readout_compare.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
