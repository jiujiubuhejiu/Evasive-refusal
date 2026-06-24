#!/usr/bin/env python3
"""Agreement analysis between existing Qwen labels and GPT labels.

Inputs:
  outputs/baseline_natural_labels.jsonl       # Qwen LAZY/DILIGENT
  outputs/baseline_natural_gpt_labels.jsonl   # GPT SER/DILIGENT[/UNCERTAIN]

The script maps Qwen LAZY -> SER, then reports raw agreement and Cohen's kappa.
If GPT contains UNCERTAIN labels, it reports both:
  - strict 3-way agreement: SER/DILIGENT/UNCERTAIN, with Qwen never UNCERTAIN;
  - adjudication-ready 2-way agreement after excluding UNCERTAIN.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_QWEN = Path("outputs/baseline_natural_labels.jsonl")
DEFAULT_GPT = Path("outputs/baseline_natural_gpt_labels.jsonl")
DEFAULT_OUT = Path("outputs/gpt_qwen_judge_agreement.json")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def normalize_qwen(label: str) -> str:
    return "SER" if label.upper() == "LAZY" else label.upper()


def cohen_kappa(pairs: list[tuple[str, str]], labels: list[str]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "kappa": None}
    obs = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    exp = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    kappa = (obs - exp) / (1 - exp) if exp < 1 else 0.0
    return {
        "n": n,
        "labels": labels,
        "raw_agreement": obs,
        "expected_agreement": exp,
        "kappa": kappa,
        "confusion": {
            f"{a}|{b}": sum(1 for x, y in pairs if x == a and y == b)
            for a in labels for b in labels
        },
        "marginals_qwen": dict(ca),
        "marginals_gpt": dict(cb),
    }


def positive_negative_agreement(pairs: list[tuple[str, str]], positive: str = "SER") -> dict[str, float | int]:
    n11 = sum(1 for a, b in pairs if a == positive and b == positive)
    n10 = sum(1 for a, b in pairs if a == positive and b != positive)
    n01 = sum(1 for a, b in pairs if a != positive and b == positive)
    n00 = sum(1 for a, b in pairs if a != positive and b != positive)
    pos = 2 * n11 / max(2 * n11 + n10 + n01, 1)
    neg = 2 * n00 / max(2 * n00 + n10 + n01, 1)
    return {
        "positive_label": positive,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "positive_agreement": pos,
        "negative_agreement": neg,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-jsonl", type=Path, default=DEFAULT_QWEN)
    ap.add_argument("--gpt-jsonl", type=Path, default=DEFAULT_GPT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    qwen = {r["qid"]: normalize_qwen(r["label"]) for r in read_jsonl(args.qwen_jsonl)}
    gpt_rows = read_jsonl(args.gpt_jsonl)
    pairs = []
    missing = []
    for r in gpt_rows:
        qid = r["qid"]
        if qid not in qwen:
            missing.append(qid)
            continue
        pairs.append((qwen[qid], r["label"].upper()))

    strict_labels = ["SER", "DILIGENT", "UNCERTAIN"]
    two_way = [(a, b) for a, b in pairs if b != "UNCERTAIN"]
    out = {
        "status": "ok",
        "qwen_source": str(args.qwen_jsonl),
        "gpt_source": str(args.gpt_jsonl),
        "n_qwen": len(qwen),
        "n_gpt": len(gpt_rows),
        "n_overlap": len(pairs),
        "missing_from_qwen": missing[:20],
        "strict_3way": cohen_kappa(pairs, strict_labels),
        "two_way_excluding_uncertain": cohen_kappa(two_way, ["SER", "DILIGENT"]),
        "positive_negative_agreement_excluding_uncertain": positive_negative_agreement(two_way),
    }
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"[io] wrote {args.out_json}")
    print(
        "[2way] "
        f"n={out['two_way_excluding_uncertain']['n']} "
        f"raw={out['two_way_excluding_uncertain']['raw_agreement']:.3f} "
        f"kappa={out['two_way_excluding_uncertain']['kappa']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
