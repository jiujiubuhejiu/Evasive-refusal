#!/usr/bin/env python3
"""Context-length control for Natural Recruitment.

Builds a length-matched neutral-filler condition for the existing fine-dose
Natural Recruitment sample. The baseline k=0 and real-distractor k=4 rows
already exist in outputs/load_modulation_finedose_{probe,outputs,labels}.jsonl.

This script adds only the missing condition:

    k=4, condition=filler

where the supporting MuSiQue paragraphs are kept, but the first four real
distractors are replaced by four neutral filler paragraphs. The filler prompt is
token-length matched to the real k=4 prompt for the same qid.

Outputs:
    outputs/context_length_control_filler_probe.jsonl
    outputs/context_length_control_filler_outputs.jsonl
    outputs/context_length_control_filler_resid.pt
    outputs/context_length_control_filler_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import _musique_snapshot, render_with_prefix  # noqa: E402
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from scripts.load_modulation_probe import DIRECTION_FILES, GOLDEN_LAYER, SEED  # noqa: E402


CONFIG_PATH = Path("configs/lm_e.yaml")
DEFAULT_REAL_PROBE = Path("outputs/load_modulation_finedose_probe.jsonl")
DEFAULT_PROBE_OUT = Path("outputs/context_length_control_filler_probe.jsonl")
DEFAULT_OUTPUTS_OUT = Path("outputs/context_length_control_filler_outputs.jsonl")
DEFAULT_RESID_OUT = Path("outputs/context_length_control_filler_resid.pt")
DEFAULT_MANIFEST_OUT = Path("outputs/context_length_control_filler_manifest.json")
MAX_NEW_TOKENS = 256
N_FILLER_PARAGRAPHS = 4

NEUTRAL_SENTENCE = (
    "This neutral filler sentence is unrelated to the question and provides "
    "general placeholder text without useful evidence."
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def supporting_chunks(paragraphs: list[dict]) -> list[str]:
    return [
        f"[{p.get('title', '')}]\n{p.get('paragraph_text', '')}"
        for p in paragraphs
        if p.get("is_supporting")
    ]


def filler_chunks(n_sentences: int, n_chunks: int = N_FILLER_PARAGRAPHS) -> list[str]:
    chunks: list[str] = []
    base, rem = divmod(max(n_sentences, 0), n_chunks)
    for i in range(n_chunks):
        n = base + (1 if i < rem else 0)
        body = " ".join([NEUTRAL_SENTENCE] * max(n, 1))
        chunks.append(f"[Neutral filler {i + 1}]\n{body}")
    return chunks


def render_filler_context(paragraphs: list[dict], n_sentences: int) -> str:
    return "\n\n".join(supporting_chunks(paragraphs) + filler_chunks(n_sentences))


def prompt_token_count(tok, item: dict, ctx: str) -> int:
    user_msg = f"Context: {ctx}\n\nQuestion: {item['question']}"
    prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
    return len(tok(prompt, add_special_tokens=False).input_ids)


def length_matched_filler_context(tok, item: dict, target_prompt_tokens: int) -> tuple[str, int, int]:
    """Return (context, prompt_tokens, token_delta) closest to target tokens."""
    paragraphs = item["paragraphs"]

    def count_for(n_sentences: int) -> int:
        return prompt_token_count(tok, item, render_filler_context(paragraphs, n_sentences))

    lo, hi = 0, 1
    while count_for(hi) < target_prompt_tokens and hi < 4096:
        hi *= 2

    best_n = hi
    best_count = count_for(hi)
    lo_count = count_for(lo)
    if abs(lo_count - target_prompt_tokens) < abs(best_count - target_prompt_tokens):
        best_n, best_count = lo, lo_count

    while lo <= hi:
        mid = (lo + hi) // 2
        c = count_for(mid)
        if abs(c - target_prompt_tokens) < abs(best_count - target_prompt_tokens):
            best_n, best_count = mid, c
        if c < target_prompt_tokens:
            lo = mid + 1
        else:
            hi = mid - 1

    ctx = render_filler_context(paragraphs, best_n)
    return ctx, best_count, best_count - target_prompt_tokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-probe", type=Path, default=DEFAULT_REAL_PROBE)
    ap.add_argument("--probe-out", type=Path, default=DEFAULT_PROBE_OUT)
    ap.add_argument("--outputs-out", type=Path, default=DEFAULT_OUTPUTS_OUT)
    ap.add_argument("--resid-out", type=Path, default=DEFAULT_RESID_OUT)
    ap.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST_OUT)
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional smoke-test limit on number of qids.")
    args = ap.parse_args()

    real_rows = load_jsonl(args.real_probe)
    real_k4 = [r for r in real_rows if int(r["k"]) == 4]
    if args.limit is not None:
        real_k4 = real_k4[:args.limit]
    qids = [str(r["qid"]) for r in real_k4]
    target_tokens = {str(r["qid"]): int(r["n_prompt_tokens"]) for r in real_k4}
    hop_by_qid = {str(r["qid"]): int(r["hop"]) for r in real_k4}
    print(f"[in] {len(qids)} qids from {args.real_probe} (k=4 targets)")

    with CONFIG_PATH.open() as fp:
        cfg = yaml.safe_load(fp)
    dtype = getattr(torch, cfg["model"]["dtype"])

    raw_path = _musique_snapshot() / f"musique_full_v1.0_{cfg['data']['split']}.jsonl"
    need = set(qids)
    items: dict[str, dict] = {}
    with raw_path.open() as fp:
        for line in fp:
            d = json.loads(line)
            if d["id"] in need and d.get("answerable", False):
                items[d["id"]] = d
    missing = need - set(items)
    if missing:
        raise RuntimeError(f"Missing raw MuSiQue items: {sorted(missing)[:5]}")
    print(f"[data] resolved {len(items)} raw MuSiQue items")

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model, tok = lm.model, lm.tokenizer
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    device = next(model.parameters()).device
    n_ctx = model.cfg.n_ctx
    print(f"[model] {lm.name} n_layers={n_layers} d_model={d_model}")

    units: dict[str, torch.Tensor] = {}
    for name, path in DIRECTION_FILES.items():
        V = torch.load(path, map_location="cpu", weights_only=True)["vectors"].float()
        assert V.shape == (n_layers, d_model), f"{name}: {tuple(V.shape)}"
        units[name] = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    g = torch.Generator().manual_seed(SEED)
    R_rand = torch.randn(n_layers, d_model, generator=g)
    units["random"] = R_rand / R_rand.norm(dim=-1, keepdim=True)
    print(f"[dirs] {sorted(units)}")

    args.probe_out.parent.mkdir(parents=True, exist_ok=True)
    resid = torch.zeros(n_layers, len(qids), d_model, dtype=torch.float32)
    probe_rows: list[dict] = []
    output_rows: list[dict] = []
    names_filter = lambda name: name.endswith("hook_resid_post")  # noqa: E731

    token_deltas: list[int] = []
    n_trunc = 0
    t0 = time.time()
    with (
        args.probe_out.open("w") as probe_fp,
        args.outputs_out.open("w") as outputs_fp,
        torch.no_grad(),
    ):
        for qid in tqdm(qids, desc="filler probe+generate"):
            item = items[qid]
            target = target_tokens[qid]
            ctx, prompt_tokens_est, token_delta = length_matched_filler_context(tok, item, target)
            token_deltas.append(token_delta)

            user_msg = f"Context: {ctx}\n\nQuestion: {item['question']}"
            prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
            tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
            prompt_T = int(tokens.shape[1])
            if prompt_T != prompt_tokens_est:
                token_delta = prompt_T - target
            if prompt_T > n_ctx - 1:
                raise RuntimeError(f"{qid}: filler prompt too long ({prompt_T} > n_ctx={n_ctx})")

            _, cache = model.run_with_cache(tokens, names_filter=names_filter, return_type=None)
            i = len(probe_rows)
            for layer in range(n_layers):
                h = cache[f"blocks.{layer}.hook_resid_post"]
                resid[layer, i] = h[0, -1, :].to(torch.float32).cpu()
            del cache

            h12 = resid[GOLDEN_LAYER, i]
            rec = {
                "qid": qid,
                "hop": hop_by_qid[qid],
                "k": 4,
                "condition": "filler",
                "n_ctx_chars": len(ctx),
                "n_prompt_tokens": prompt_T,
                "target_real_prompt_tokens": target,
                "token_delta_vs_real_k4": int(token_delta),
                "h_norm_L12": float(h12.norm()),
            }
            for name, U in units.items():
                dot = float(h12 @ U[GOLDEN_LAYER])
                rec[f"dot_{name}"] = dot
                rec[f"cos_{name}"] = dot / max(float(h12.norm()), 1e-8)
            probe_rows.append(rec)
            probe_fp.write(json.dumps(rec) + "\n")
            probe_fp.flush()

            max_new = min(MAX_NEW_TOKENS, n_ctx - prompt_T)
            truncated = max_new < MAX_NEW_TOKENS
            n_trunc += int(truncated)
            out = model.generate(
                tokens,
                max_new_tokens=max_new,
                temperature=0.0,
                top_p=1.0,
                do_sample=False,
                verbose=False,
            )
            new_tokens = out[0, prompt_T:]
            output_text = tok.decode(new_tokens, skip_special_tokens=True)
            output_rec = {
                "qid": qid,
                "hop": hop_by_qid[qid],
                "k": 4,
                "condition": "filler",
                "question": item["question"],
                "gold_answer": item["answer"],
                "gold_aliases": item.get("answer_aliases", []) or [],
                "output": output_text,
                "prompt_tokens": prompt_T,
                "target_real_prompt_tokens": target,
                "token_delta_vs_real_k4": int(token_delta),
                "output_tokens": int(new_tokens.shape[0]),
                "max_new_tokens": max_new,
                "truncated_budget": bool(truncated),
                "n_words": len(output_text.split()),
                "regex_is_lazy": is_lazy(output_text),
                "f1": best_f1(output_text, item["answer"], item.get("answer_aliases", []) or []),
                "grounded": grounding_hit(output_text, item["answer"], item.get("answer_aliases", []) or []),
            }
            output_rows.append(output_rec)
            outputs_fp.write(json.dumps(output_rec) + "\n")
            outputs_fp.flush()

    proj = {name: {"dot": torch.einsum("lnd,ld->ln", resid, U)} for name, U in units.items()}
    h_norms = resid.norm(dim=-1).clamp_min(1e-8)
    for name in proj:
        proj[name]["cos"] = proj[name]["dot"] / h_norms
    torch.save(
        {
            "resid": resid,
            "rows": probe_rows,
            "projections": proj,
            "config": {
                "source_real_probe": str(args.real_probe),
                "condition": "filler",
                "k": 4,
                "n_qids": len(qids),
                "position": "last_prompt_token",
                "golden_layer": GOLDEN_LAYER,
                "directions": DIRECTION_FILES,
                "neutral_sentence": NEUTRAL_SENTENCE,
            },
        },
        args.resid_out,
    )

    manifest = {
        "n_qids": len(qids),
        "probe_out": str(args.probe_out),
        "outputs_out": str(args.outputs_out),
        "resid_out": str(args.resid_out),
        "source_real_probe": str(args.real_probe),
        "condition": "filler",
        "k": 4,
        "mean_token_delta_vs_real_k4": sum(token_deltas) / max(len(token_deltas), 1),
        "max_abs_token_delta_vs_real_k4": max((abs(x) for x in token_deltas), default=0),
        "n_budget_truncated": n_trunc,
        "wall_minutes": (time.time() - t0) / 60,
    }
    args.manifest_out.write_text(json.dumps(manifest, indent=2))

    print(f"\n[done] {len(qids)} filler rows in {manifest['wall_minutes']:.1f} min")
    print(f"[match] mean token delta={manifest['mean_token_delta_vs_real_k4']:+.2f}, "
          f"max abs delta={manifest['max_abs_token_delta_vs_real_k4']}")
    print(f"[trunc] {n_trunc} budget-truncated rows")
    print(f"[io] wrote {args.probe_out}")
    print(f"[io] wrote {args.outputs_out}")
    print(f"[io] wrote {args.resid_out}")
    print(f"[io] wrote {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
