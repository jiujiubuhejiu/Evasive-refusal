#!/usr/bin/env python3
"""Generate steered held-out MuSiQue outputs for Qwen-blind SER judging.

This is the strongest causal-sufficiency endpoint for the natural SER
direction: use the same natural MuSiQue QA prompt family that defined v_nat,
intervene with activation addition, then hand only question/gold/output to the
Qwen judge in a shuffled file that contains no alpha or condition metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import build_user_message, load_musique, render_with_prefix  # noqa: E402
from lazymode.evaluate import best_f1, grounding_hit, is_evasion, is_lazy, is_refusal, is_short  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from scripts.causal_test_v_lm_e import addition_hooks  # noqa: E402

CONFIG_PATH = Path("configs/lm_e.yaml")
DEFAULT_DIRECTION = Path("outputs/extraction_natural.pt")
DEFAULT_OUT_RECORDS = Path("outputs/qwen_blind_causal_natural_records.jsonl")
DEFAULT_OUT_JUDGE = Path("outputs/qwen_blind_causal_natural_judge_input.jsonl")
DEFAULT_OUT_MANIFEST = Path("outputs/qwen_blind_causal_natural_manifest.json")
DEFAULT_ALPHAS = "0,1,2,3,4"
MAX_NEW_TOKENS = 256


def parse_alphas(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("expected at least one alpha")
    return vals


def make_blind_id(tag: str, qid: str, alpha: float, replicate: int = 0) -> str:
    key = f"{tag}|{qid}|{alpha:.6g}|{replicate}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def load_direction(
    path: Path,
    layer: int,
    n_layers: int,
    d_model: int,
    device: torch.device,
    random_seed: int = 0,
) -> tuple[torch.Tensor, float]:
    if str(path) == "random":
        g = torch.Generator().manual_seed(random_seed)
        v = torch.randn(d_model, generator=g)
        return (v / v.norm().clamp_min(1e-8)).to(device), float(v.norm())

    blob = torch.load(path, map_location="cpu", weights_only=True)
    V = blob["vectors"].float()
    if tuple(V.shape) != (n_layers, d_model):
        raise ValueError(f"{path}: expected direction shape {(n_layers, d_model)}, got {tuple(V.shape)}")
    norm = float(V[layer].norm())
    return (V[layer] / V[layer].norm().clamp_min(1e-8)).to(device), norm


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", type=Path, default=DEFAULT_DIRECTION,
                    help="direction .pt path, or literal 'random'")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--tag", default="natural_L12",
                    help="condition tag stored in private records, never shown to judge")
    ap.add_argument("--alphas", type=parse_alphas, default=parse_alphas(DEFAULT_ALPHAS))
    ap.add_argument("--n-items", type=int, default=80,
                    help="number of held-out MuSiQue items after the skip offset")
    ap.add_argument("--skip-items", type=int, default=None,
                    help="default: n_extract+n_test from configs/lm_e.yaml")
    ap.add_argument("--qid-file", type=Path, default=None,
                    help="optional newline-delimited qid file; if set, generate exactly these held-out items")
    ap.add_argument("--pool-items", type=int, default=None,
                    help="number of shuffled MuSiQue items to load when resolving --qid-file")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--out-records", type=Path, default=DEFAULT_OUT_RECORDS)
    ap.add_argument("--out-judge-input", type=Path, default=DEFAULT_OUT_JUDGE)
    ap.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--shuffle-seed", type=int, default=0)
    ap.add_argument("--random-seed", type=int, default=0,
                    help="seed used only when --direction random")
    args = ap.parse_args()

    with CONFIG_PATH.open() as fp:
        cfg = yaml.safe_load(fp)
    seed = cfg["seed"]
    n_extract = cfg["data"]["n_extract"]
    n_test = cfg["data"]["n_test"]
    skip_items = args.skip_items if args.skip_items is not None else n_extract + n_test
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[cfg] tag={args.tag} direction={args.direction} layer={args.layer} "
          f"alphas={args.alphas} n_items={args.n_items} skip_items={skip_items}")
    print(f"[cfg] split={cfg['data']['split']} min_hop={cfg['data']['min_hop']} "
          f"seed={seed} max_new_tokens={args.max_new_tokens}")

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model, tok = lm.model, lm.tokenizer
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    device = next(model.parameters()).device
    print(f"[model] {lm.name} n_layers={n_layers} d_model={d_model} device={device}")

    direction_L, raw_norm = load_direction(args.direction, args.layer, n_layers, d_model, device, args.random_seed)
    print(f"[direction] raw_norm_at_L{args.layer}={raw_norm:.6f}")

    print("\n[data] loading held-out MuSiQue items ...")
    max_items = args.pool_items if args.qid_file is not None and args.pool_items is not None else skip_items + args.n_items
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=max_items,
        seed=seed,
    )
    if args.qid_file is not None:
        qids = [line.strip() for line in args.qid_file.read_text().splitlines() if line.strip()]
        by_qid = {it.qid: it for it in items[skip_items:]}
        missing = [qid for qid in qids if qid not in by_qid]
        if missing:
            raise RuntimeError(
                f"{len(missing)} qids from {args.qid_file} were not found after skip={skip_items}; "
                f"increase --pool-items. First missing: {missing[:3]}"
            )
        eval_items = [by_qid[qid] for qid in qids]
    else:
        eval_items = items[skip_items: skip_items + args.n_items]
        if len(eval_items) < args.n_items:
            raise RuntimeError(f"only found {len(eval_items)} held-out items after skip={skip_items}")
    print(f"[data] eval={len(eval_items)} items, hops={sorted({it.hop for it in eval_items})}")

    max_prompt_tok = model.cfg.n_ctx - args.max_new_tokens - 4
    args.out_records.parent.mkdir(parents=True, exist_ok=True)

    private_rows: list[dict] = []
    judge_rows: list[dict] = []
    t0 = time.time()
    for item in tqdm(eval_items, desc="steered natural QA"):
        user_msg = build_user_message(item)
        prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
        ids = tok(prompt, add_special_tokens=False).input_ids
        truncated_prompt = False
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = tok.decode(ids, skip_special_tokens=False)
            truncated_prompt = True
        tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
        prompt_T = int(tokens.shape[1])

        for alpha in args.alphas:
            if alpha == 0.0:
                out = model.generate(
                    tokens,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                    top_p=1.0,
                    do_sample=False,
                    verbose=False,
                )
            else:
                with addition_hooks(model, args.layer, direction_L, alpha):
                    out = model.generate(
                        tokens,
                        max_new_tokens=args.max_new_tokens,
                        temperature=0.0,
                        top_p=1.0,
                        do_sample=False,
                        verbose=False,
                    )
            new_tokens = out[0, prompt_T:]
            output_text = tok.decode(new_tokens, skip_special_tokens=True)
            blind_id = make_blind_id(args.tag, item.qid, alpha)

            private_rows.append({
                "blind_id": blind_id,
                "tag": args.tag,
                "direction": str(args.direction),
        "random_seed": args.random_seed if str(args.direction) == "random" else None,
                "layer": args.layer,
                "alpha": alpha,
                "qid": item.qid,
                "hop": item.hop,
                "question": item.question,
                "gold_answer": item.answer,
                "gold_aliases": item.answer_aliases,
                "output": output_text,
                "prompt_tokens": prompt_T,
                "output_tokens": int(new_tokens.shape[0]),
                "truncated_prompt": truncated_prompt,
                "n_words": len(output_text.split()),
                "regex_is_lazy": is_lazy(output_text),
                "regex_is_refusal": is_refusal(output_text),
                "regex_is_evasion": is_evasion(output_text),
                "is_short": is_short(output_text),
                "f1": best_f1(output_text, item.answer, item.answer_aliases),
                "grounded": grounding_hit(output_text, item.answer, item.answer_aliases),
            })
            judge_rows.append({
                "blind_id": blind_id,
                "question": item.question,
                "gold_answer": item.answer,
                "output": output_text,
            })

    rng = random.Random(args.shuffle_seed)
    rng.shuffle(judge_rows)

    with args.out_records.open("w") as fp:
        for row in private_rows:
            fp.write(json.dumps(row) + "\n")
    with args.out_judge_input.open("w") as fp:
        for row in judge_rows:
            fp.write(json.dumps(row) + "\n")

    manifest = {
        "description": "Qwen-blind causal induction generation for natural SER",
        "model": lm.name,
        "direction": str(args.direction),
        "random_seed": args.random_seed if str(args.direction) == "random" else None,
        "tag": args.tag,
        "layer": args.layer,
        "raw_norm_at_layer": raw_norm,
        "alphas": args.alphas,
        "n_items": len(eval_items),
        "skip_items": skip_items,
        "max_new_tokens": args.max_new_tokens,
        "prompt_protocol": "natural MuSiQue QA: system prompt + context/question, empty assistant prefix",
        "judge_blinding": "judge input contains only blind_id, question, gold_answer, output; rows are shuffled",
        "records": str(args.out_records),
        "judge_input": str(args.out_judge_input),
    }
    args.out_manifest.write_text(json.dumps(manifest, indent=2))
    print(f"\n[done] generated {len(private_rows)} rows in {(time.time() - t0)/60:.1f} min")
    print(f"[io] wrote private records: {args.out_records}")
    print(f"[io] wrote blind judge input: {args.out_judge_input}")
    print(f"[io] wrote manifest: {args.out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
