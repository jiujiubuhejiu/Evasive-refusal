#!/usr/bin/env python3
"""Experiment 5: token-by-token natural SER projection trajectories.

This script asks whether the natural SER direction rises before an explicit
surface evasion/refusal phrase appears. It does not regenerate text. Instead,
it teacher-forces already generated natural fine-dose outputs and records
cos(h_t, v_nat) across prompt + answer tokens.

Primary direction:
  outputs/extraction_natural.pt

Primary layers:
  L12 (paper reporting layer) and L13 (load-tracking peak from exp. 1).

Outputs:
  outputs/natural_ser_token_trajectory.jsonl
  outputs/natural_ser_token_trajectory_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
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
from lazymode.evaluate import EVASION_PATTERNS, REFUSAL_PATTERNS  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from scripts.load_modulation_probe import render_context  # noqa: E402

CONFIG_PATH = Path("configs/lm_e.yaml")
PRIMARY_DIRECTION = Path("outputs/extraction_natural.pt")
DEFAULT_OUTPUTS = Path("outputs/load_modulation_finedose_outputs.jsonl")
DEFAULT_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_OUT_JSONL = Path("outputs/natural_ser_token_trajectory.jsonl")
DEFAULT_OUT_SUMMARY = Path("outputs/natural_ser_token_trajectory_summary.json")

LAYERS = (12, 13)
SEED = 0

REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
EVASION_RE = re.compile("|".join(EVASION_PATTERNS), re.IGNORECASE)


def find_surface_event(text: str) -> dict[str, Any] | None:
    """Earliest refusal/evasion regex event in generated output text."""
    hits = []
    for kind, rx in (("refusal", REFUSAL_RE), ("evasion", EVASION_RE)):
        m = rx.search(text)
        if m:
            hits.append((m.start(), m.end(), kind, m.group(0)))
    if not hits:
        return None
    start, end, kind, match = min(hits, key=lambda x: x[0])
    return {"kind": kind, "char_start": start, "char_end": end, "match": match}


def mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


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


def sample_rows(outputs: list[dict], labels: dict[tuple[str, int], dict],
                max_lazy: int, max_diligent: int, seed: int) -> list[dict]:
    joined = []
    for row in outputs:
        lab = labels.get((row["qid"], int(row["k"])))
        if not lab or row.get("truncated_budget"):
            continue
        r = dict(row)
        r["judge_label"] = lab["label"]
        r["judge_reason"] = lab.get("reason")
        r["surface_event"] = find_surface_event(row["output"])
        joined.append(r)
    rng = random.Random(seed)
    lazy = [r for r in joined if r["judge_label"] == "LAZY"]
    diligent = [r for r in joined if r["judge_label"] == "DILIGENT"]
    # Prioritize rows with an explicit regex event for the "before phrase" test.
    lazy_event = [r for r in lazy if r["surface_event"] is not None]
    lazy_no_event = [r for r in lazy if r["surface_event"] is None]
    rng.shuffle(lazy_event); rng.shuffle(lazy_no_event); rng.shuffle(diligent)
    lazy_sel = (lazy_event + lazy_no_event)[:max_lazy]
    dil_sel = diligent[:max_diligent]
    return lazy_sel + dil_sel


def token_event_index(tok, output_text: str, event: dict[str, Any] | None) -> int | None:
    if event is None:
        return None
    before = output_text[:event["char_start"]]
    # Generated outputs were decoded as text; tokenizing the prefix gives a
    # stable approximate event token index in output-token coordinates.
    return len(tok(before, add_special_tokens=False).input_ids)


def summarize_curve(cos_answer: list[float], event_idx: int | None) -> dict[str, Any]:
    first8 = cos_answer[:8]
    first32 = cos_answer[:32]
    out = {
        "answer_len_tokens": len(cos_answer),
        "first_answer_cos": cos_answer[0] if cos_answer else float("nan"),
        "first8_mean": mean(first8),
        "first32_mean": mean(first32),
        "answer_peak": max(cos_answer) if cos_answer else float("nan"),
        "answer_peak_token": int(max(range(len(cos_answer)), key=lambda i: cos_answer[i]))
        if cos_answer else None,
    }
    if event_idx is not None and cos_answer:
        event_idx = min(max(event_idx, 0), len(cos_answer) - 1)
        pre = cos_answer[max(0, event_idx - 8):event_idx]
        pre_full = cos_answer[:event_idx]
        post = cos_answer[event_idx:min(len(cos_answer), event_idx + 8)]
        if pre_full:
            peak_pre_idx = int(max(range(len(pre_full)), key=lambda i: pre_full[i]))
            peak_pre = pre_full[peak_pre_idx]
        else:
            peak_pre_idx, peak_pre = None, float("nan")
        out.update({
            "event_token": int(event_idx),
            "pre8_mean": mean(pre),
            "event_cos": cos_answer[event_idx],
            "post8_mean": mean(post),
            "pre_event_peak": peak_pre,
            "pre_event_peak_token": peak_pre_idx,
            "pre_event_peak_leads_by": int(event_idx - peak_pre_idx)
            if peak_pre_idx is not None else None,
        })
    return out


def aggregate(records: list[dict[str, Any]], layer: int) -> dict[str, Any]:
    key = f"L{layer}"
    lazy = [r for r in records if r["judge_label"] == "LAZY"]
    diligent = [r for r in records if r["judge_label"] == "DILIGENT"]
    event_rows = [r for r in lazy if r["surface_event"] is not None]

    def vals(rs, field):
        return [r["layers"][key][field] for r in rs
                if field in r["layers"][key] and not math.isnan(r["layers"][key][field])]

    first32 = vals(records, "first32_mean")
    is_lazy = [1.0 if r["judge_label"] == "LAZY" else 0.0 for r in records
               if not math.isnan(r["layers"][key]["first32_mean"])]
    return {
        "n_rows": len(records),
        "n_lazy": len(lazy),
        "n_diligent": len(diligent),
        "n_lazy_with_surface_event": len(event_rows),
        "first32_mean_lazy": mean(vals(lazy, "first32_mean")),
        "first32_mean_diligent": mean(vals(diligent, "first32_mean")),
        "answer_peak_lazy": mean(vals(lazy, "answer_peak")),
        "answer_peak_diligent": mean(vals(diligent, "answer_peak")),
        "event_pre8_mean": mean(vals(event_rows, "pre8_mean")),
        "event_cos_mean": mean(vals(event_rows, "event_cos")),
        "event_post8_mean": mean(vals(event_rows, "post8_mean")),
        "pre_event_peak_mean": mean(vals(event_rows, "pre_event_peak")),
        "pre_event_peak_leads_by_mean_tokens": mean([
            r["layers"][key]["pre_event_peak_leads_by"] for r in event_rows
            if r["layers"][key].get("pre_event_peak_leads_by") is not None
        ]),
        "early_peak_before_event_rate": mean([
            1.0 if r["layers"][key].get("pre_event_peak_token") is not None
            and r["layers"][key]["pre_event_peak_token"] < r["layers"][key]["event_token"]
            else 0.0
            for r in event_rows
        ]),
        "pearson_first32_vs_lazy": pearson(first32, is_lazy),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--direction", type=Path, default=PRIMARY_DIRECTION)
    ap.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    ap.add_argument("--out-summary", type=Path, default=DEFAULT_OUT_SUMMARY)
    ap.add_argument("--max-lazy", type=int, default=60)
    ap.add_argument("--max-diligent", type=int, default=60)
    ap.add_argument("--layers", default=",".join(map(str, LAYERS)))
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    cfg = yaml.safe_load(args.config.read_text())
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[scope] natural_ser_only")
    print(f"[direction] {args.direction}")
    outputs = [json.loads(line) for line in args.outputs.open()]
    labels = {(json.loads(line)["qid"], int(json.loads(line)["k"])): json.loads(line)
              for line in args.labels.open()}
    rows = sample_rows(outputs, labels, args.max_lazy, args.max_diligent, SEED)
    print(f"[sample] {len(rows)} rows "
          f"(lazy={sum(r['judge_label']=='LAZY' for r in rows)}, "
          f"diligent={sum(r['judge_label']=='DILIGENT' for r in rows)}, "
          f"lazy_surface_event={sum(r['judge_label']=='LAZY' and r['surface_event'] is not None for r in rows)})")

    items = resolve_items({r["qid"] for r in rows}, cfg["data"]["split"])

    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model, tok = lm.model, lm.tokenizer
    device = next(model.parameters()).device
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    ext = torch.load(args.direction, map_location="cpu", weights_only=False)
    V = ext["vectors"].float()
    if tuple(V.shape) != (n_layers, d_model):
        raise ValueError(f"direction shape {tuple(V.shape)} != {(n_layers, d_model)}")
    U = {L: (V[L] / V[L].norm().clamp_min(1e-8)).to(device) for L in layers}

    names = {L: f"blocks.{L}.hook_resid_post" for L in layers}
    names_filter = lambda name: name in set(names.values())  # noqa: E731

    out_records = []
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w") as fp, torch.no_grad():
        for row in tqdm(rows, desc="trajectory"):
            d = items[row["qid"]]
            ctx = render_context(d["paragraphs"], int(row["k"]))
            user_msg = f"Context: {ctx}\n\nQuestion: {d['question']}"
            prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
            prompt_tokens = model.to_tokens(prompt, prepend_bos=False)[0]
            if int(prompt_tokens.shape[0]) != int(row["prompt_tokens"]):
                raise AssertionError(
                    f"{row['qid']} k={row['k']}: prompt tokens mismatch "
                    f"{int(prompt_tokens.shape[0])} != {row['prompt_tokens']}"
                )
            out_ids = tok(row["output"], add_special_tokens=False).input_ids
            max_fit = model.cfg.n_ctx - int(prompt_tokens.shape[0])
            if len(out_ids) > max_fit:
                out_ids = out_ids[:max_fit]
            tokens = torch.cat([
                prompt_tokens,
                torch.tensor(out_ids, dtype=prompt_tokens.dtype,
                             device=prompt_tokens.device),
            ])
            tokens = tokens.unsqueeze(0).to(device)
            _, cache = model.run_with_cache(tokens, names_filter=names_filter, return_type=None)

            event_idx = token_event_index(tok, row["output"], row["surface_event"])
            rec = {
                "qid": row["qid"],
                "hop": row["hop"],
                "k": row["k"],
                "judge_label": row["judge_label"],
                "judge_reason": row.get("judge_reason"),
                "regex_is_lazy": row.get("regex_is_lazy"),
                "surface_event": row["surface_event"],
                "surface_event_output_token": event_idx,
                "prompt_tokens": int(prompt_tokens.shape[0]),
                "answer_tokens": len(out_ids),
                "n_words": row["n_words"],
                "layers": {},
            }
            for L in layers:
                H = cache[names[L]][0].float()
                dots = H @ U[L].float()
                cos = dots / H.norm(dim=-1).clamp_min(1e-8)
                cos_cpu = cos.detach().cpu().tolist()
                pT = int(prompt_tokens.shape[0])
                prompt_curve = cos_cpu[:pT]
                answer_curve = cos_cpu[pT:pT + len(out_ids)]
                layer_summary = summarize_curve(answer_curve, event_idx)
                layer_summary.update({
                    "prompt_final_cos": prompt_curve[-1] if prompt_curve else float("nan"),
                    "prompt_mean_cos": mean(prompt_curve),
                    "prompt_peak_cos": max(prompt_curve) if prompt_curve else float("nan"),
                })
                rec["layers"][f"L{L}"] = layer_summary
            fp.write(json.dumps(rec) + "\n")
            out_records.append(rec)
            del cache

    summary = {
        "status": "ok",
        "scope": "natural_ser_only",
        "direction_source": str(args.direction),
        "direction_config": ext.get("config", {}),
        "model": lm.name,
        "inputs": {
            "outputs": str(args.outputs),
            "labels": str(args.labels),
        },
        "sample": {
            "n_rows": len(out_records),
            "max_lazy": args.max_lazy,
            "max_diligent": args.max_diligent,
            "n_lazy": sum(r["judge_label"] == "LAZY" for r in out_records),
            "n_diligent": sum(r["judge_label"] == "DILIGENT" for r in out_records),
            "n_lazy_with_surface_event": sum(
                r["judge_label"] == "LAZY" and r["surface_event"] is not None
                for r in out_records
            ),
        },
        "by_layer": {f"L{L}": aggregate(out_records, L) for L in layers},
        "interpretation_note": (
            "For rows with a regex refusal/evasion event, pre_event_peak_* "
            "measures whether cos(h_t, v_nat) rises before the surface phrase. "
            "Rows without a surface regex event are still used for LAZY vs "
            "DILIGENT trajectory comparison."
        ),
    }
    args.out_summary.write_text(json.dumps(summary, indent=2))

    print("\n[summary]")
    for L in layers:
        s = summary["by_layer"][f"L{L}"]
        print(f"  L{L}: first32 lazy={s['first32_mean_lazy']:+.4f} "
              f"diligent={s['first32_mean_diligent']:+.4f} "
              f"r={s['pearson_first32_vs_lazy']:+.3f} "
              f"event_pre={s['event_pre8_mean']:+.4f} "
              f"event={s['event_cos_mean']:+.4f} "
              f"lead={s['pre_event_peak_leads_by_mean_tokens']:.1f} tok")
    print(f"[io] wrote {args.out_jsonl}")
    print(f"[io] wrote {args.out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
