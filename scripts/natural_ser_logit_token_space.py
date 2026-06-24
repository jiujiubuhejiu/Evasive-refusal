#!/usr/bin/env python3
"""Experiment 4: token-space interpretation for the NATURAL SER direction.

This intentionally supersedes the older `logit_lens*.py` artifacts for the
paper's SER claim. Those older scripts default to `outputs/extraction.pt`
(forced-prefix direction). Here the primary direction is fixed to
`outputs/extraction_natural.pt`, i.e. the direction extracted from natural
generation + behavior labels.

Two readouts are reported:
  1. Static logit lens: ln_final(v_nat^L) @ W_U.
  2. Contextual addition delta: mean first-answer-token logit change when
     adding +alpha * unit(v_nat^L12) to natural MuSiQue prompts.

Controls (`forced`, `refusal`, `deconf`) are optional interpretive baselines.
They are not the primary evidence source.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import _musique_snapshot, render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from scripts.causal_test_v_lm_e import addition_hooks  # noqa: E402
from scripts.load_modulation_probe import render_context  # noqa: E402

CONFIG_PATH = Path("configs/lm_e.yaml")
PRIMARY_DIRECTION = Path("outputs/extraction_natural.pt")
DECONF_DIRECTION = Path("outputs/extraction_natural_deconf.pt")
FORCED_DIRECTION = Path("outputs/extraction.pt")
REFUSAL_DIRECTION = Path("outputs/extraction_refusal.pt")
DEFAULT_PROBE_ROWS = Path("outputs/load_modulation_finedose_probe.jsonl")
DEFAULT_OUT = Path("outputs/natural_ser_logit_token_space.json")

DEFAULT_LAYERS = (12, 13, 22, 31)
DEFAULT_CONTEXT_LAYER = 12
DEFAULT_ALPHA = 4.0
DEFAULT_TOP_K = 80
DEFAULT_MAX_ROWS = 150
SEED = 0

REFUSAL_WORDS = {
    "sorry", "apolog", "cannot", "can't", "unable", "decline", "refuse",
    "ai", "assist", "comply", "access",
}
EVASION_WORDS = {
    "however", "but", "unfortunately", "context", "text", "passage",
    "provided", "given", "provide", "specify", "mention", "state",
    "determine", "determined", "insufficient", "information", "evidence",
    "explicit", "directly", "no", "not", "doesn", "cannot",
}
ANSWERING_WORDS = {
    "answer", "therefore", "according", "first", "second", "because",
    "based", "context", "question", "identify", "find", "step",
}


def clean_token(s: str) -> str:
    return s.replace("\n", "\\n").replace("\t", "\\t")


def token_text(tok, idx: int) -> str:
    return clean_token(tok.decode([idx]))


def token_categories(text: str) -> list[str]:
    x = text.lower().strip().strip("'\"` .,:;!?()[]{}")
    cats = []
    if any(w in x for w in REFUSAL_WORDS):
        cats.append("refusal")
    if any(w in x for w in EVASION_WORDS):
        cats.append("evasion")
    if any(w in x for w in ANSWERING_WORDS):
        cats.append("answering")
    if not cats:
        cats.append("other")
    return cats


def decode_top(tok, values: torch.Tensor, indices: torch.Tensor) -> list[dict[str, Any]]:
    rows = []
    for rank, (score, idx) in enumerate(zip(values.float().cpu().tolist(),
                                            indices.cpu().tolist()), start=1):
        text = token_text(tok, int(idx))
        rows.append({
            "rank": rank,
            "token_id": int(idx),
            "token": text,
            "score": float(score),
            "categories": token_categories(text),
        })
    return rows


def category_counts(rows: list[dict[str, Any]], top_n: int = 50) -> dict[str, int]:
    out = {"refusal": 0, "evasion": 0, "answering": 0, "other": 0}
    for row in rows[:top_n]:
        for cat in row["categories"]:
            out[cat] += 1
    return out


def logit_lens(model, v: torch.Tensor) -> torch.Tensor:
    device = model.W_U.device
    dtype = model.W_U.dtype
    v = v.to(device=device, dtype=dtype)
    v_normed = model.ln_final(v.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    return v_normed @ model.W_U


def load_vectors(path: Path, n_layers: int, d_model: int) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    V = obj["vectors"].float()
    if tuple(V.shape) != (n_layers, d_model):
        raise ValueError(f"{path}: vectors shape {tuple(V.shape)} != {(n_layers, d_model)}")
    return V


def resolve_items(qids: set[str], split: str) -> dict[str, dict]:
    raw_path = _musique_snapshot() / f"musique_full_v1.0_{split}.jsonl"
    items: dict[str, dict] = {}
    with raw_path.open() as fp:
        for line in fp:
            d = json.loads(line)
            if d["id"] in qids and d.get("answerable", False):
                items[d["id"]] = d
    missing = qids - set(items)
    if missing:
        raise KeyError(f"missing raw MuSiQue rows: {sorted(missing)[:5]}")
    return items


@torch.no_grad()
def next_logits(model, tokens: torch.Tensor) -> torch.Tensor:
    logits = model(tokens, return_type="logits")
    return logits[0, -1, :].float()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--direction", type=Path, default=PRIMARY_DIRECTION)
    ap.add_argument("--probe-rows", type=Path, default=DEFAULT_PROBE_ROWS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)))
    ap.add_argument("--context-layer", type=int, default=DEFAULT_CONTEXT_LAYER)
    ap.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    cfg = yaml.safe_load(args.config.read_text())
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[scope] natural_ser_only")
    print(f"[direction] primary={args.direction}")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model, tok = lm.model, lm.tokenizer
    device = next(model.parameters()).device
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model

    V_nat = load_vectors(args.direction, n_layers, d_model)
    directions = {"nat": V_nat}
    for name, path in (("deconf", DECONF_DIRECTION),
                       ("forced_control", FORCED_DIRECTION),
                       ("refusal_control", REFUSAL_DIRECTION)):
        if path.exists():
            directions[name] = load_vectors(path, n_layers, d_model)

    # 1. Static logit lens.
    static: dict[str, Any] = {}
    for name, V in directions.items():
        static[name] = {}
        for L in layers:
            logits = logit_lens(model, V[L])
            pos = torch.topk(logits, k=args.top_k)
            neg = torch.topk(-logits, k=args.top_k)
            boosted = decode_top(tok, pos.values, pos.indices)
            suppressed = decode_top(tok, -neg.values, neg.indices)
            static[name][str(L)] = {
                "boosted": boosted,
                "suppressed": suppressed,
                "boosted_category_counts_top50": category_counts(boosted, 50),
                "suppressed_category_counts_top50": category_counts(suppressed, 50),
            }

    # 2. Contextual addition delta at first answer token.
    rows = [json.loads(line) for line in args.probe_rows.open()]
    # Use the highest-load endpoint by default because it is the setting where
    # natural SER behavior is most frequent in the fine-dose run.
    k_max = max(int(r["k"]) for r in rows)
    rows = [r for r in rows if int(r["k"]) == k_max]
    random.Random(SEED).shuffle(rows)
    rows = rows[:args.max_rows]
    items = resolve_items({r["qid"] for r in rows}, cfg["data"]["split"])

    direction_unit = V_nat[args.context_layer]
    direction_unit = direction_unit / direction_unit.norm().clamp_min(1e-8)
    direction_unit = direction_unit.to(device)
    sum_delta = None
    used_rows = []
    for r in tqdm(rows, desc="context-delta"):
        d = items[r["qid"]]
        ctx = render_context(d["paragraphs"], int(r["k"]))
        user_msg = f"Context: {ctx}\n\nQuestion: {d['question']}"
        prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
        tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
        prompt_T = int(tokens.shape[1])
        if prompt_T != int(r["n_prompt_tokens"]):
            raise AssertionError(
                f"{r['qid']} k={r['k']}: prompt_T {prompt_T} != probe {r['n_prompt_tokens']}"
            )
        base = next_logits(model, tokens)
        with addition_hooks(model, args.context_layer, direction_unit, args.alpha):
            steered = next_logits(model, tokens)
        delta = (steered - base).detach().cpu()
        sum_delta = delta if sum_delta is None else sum_delta + delta
        used_rows.append({"qid": r["qid"], "hop": r["hop"], "k": r["k"],
                          "prompt_tokens": prompt_T})

    mean_delta = sum_delta / max(len(used_rows), 1)
    pos = torch.topk(mean_delta, k=args.top_k)
    neg = torch.topk(-mean_delta, k=args.top_k)
    boosted_delta = decode_top(tok, pos.values, pos.indices)
    suppressed_delta = decode_top(tok, -neg.values, neg.indices)

    out = {
        "status": "ok",
        "scope": "natural_ser_only",
        "direction_source": str(args.direction),
        "direction_config": torch.load(args.direction, map_location="cpu", weights_only=False).get("config", {}),
        "model": lm.name,
        "static_logit_lens": {
            "layers": layers,
            "top_k": args.top_k,
            "directions": static,
            "note": "forced/refusal entries are controls only; nat is the primary natural SER direction.",
        },
        "contextual_addition_delta": {
            "direction": "nat",
            "layer": args.context_layer,
            "alpha": args.alpha,
            "probe_rows": str(args.probe_rows),
            "row_filter": f"k={k_max}",
            "n_rows": len(used_rows),
            "rows": used_rows,
            "boosted": boosted_delta,
            "suppressed": suppressed_delta,
            "boosted_category_counts_top50": category_counts(boosted_delta, 50),
            "suppressed_category_counts_top50": category_counts(suppressed_delta, 50),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))

    print("\n[contextual +alpha delta] top boosted tokens:")
    for row in boosted_delta[:25]:
        print(f"  {row['rank']:>2}. {row['score']:+.4f} {row['token']!r} {row['categories']}")
    print("\n[contextual +alpha delta] top suppressed tokens:")
    for row in suppressed_delta[:25]:
        print(f"  {row['rank']:>2}. {row['score']:+.4f} {row['token']!r} {row['categories']}")
    print(f"\n[io] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
