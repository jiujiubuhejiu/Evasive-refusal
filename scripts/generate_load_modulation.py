#!/usr/bin/env python3
"""②b stage 1: natural generation under load modulation.

Generates the model's NATURAL answer (greedy, 256 tokens, empty assistant
prefix — identical protocol to scripts/extract_natural_baseline.py) for the
exact 450 (item, k) renderings probed in ②a. The behavioral question ②a
cannot answer: does the load-induced shift along v_nat translate into a
higher behavioral lazy RATE at k=8 vs k=0?

Stimulus identity: prompts are re-rendered with the same render_context()
imported from the probe script, and each re-render is asserted to match the
token count recorded in load_modulation_probe.jsonl.

Budget caveat: 14/450 rows (all k=8) exceed n_ctx − 256 (TransformerLens
hard-caps Llama-3.1 at n_ctx=2048). For those rows max_new_tokens is reduced
to fit and the row is flagged `truncated_budget`. Pre-declared analysis rule:
PRIMARY analysis excludes every qid with a flagged row (clean 136-pair
design — exclusion is conservative, it removes the highest-load items);
the full 150-pair set is the sensitivity analysis.

Output: outputs/load_modulation_outputs.jsonl  (judge-ready records)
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

from load_modulation_probe import render_context  # noqa: E402  (scripts/ dir)
from lazymode.data import (  # noqa: E402
    _musique_snapshot,
    render_with_prefix,
)
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
DEFAULT_IN_ROWS = Path("outputs/load_modulation_probe.jsonl")
DEFAULT_OUT_JSONL = Path("outputs/load_modulation_outputs.jsonl")
MAX_NEW_TOKENS = 256


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-rows", type=Path, default=DEFAULT_IN_ROWS)
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    args = ap.parse_args()
    in_rows = args.in_rows
    out_jsonl = args.out_jsonl

    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    dtype = getattr(torch, cfg["model"]["dtype"])

    rows = [json.loads(l) for l in in_rows.open()]
    print(f"[in] {len(rows)} probe rows from {in_rows}")

    # qid -> raw MuSiQue item (question, answer, aliases, paragraphs).
    raw_path = _musique_snapshot() / f"musique_full_v1.0_{cfg['data']['split']}.jsonl"
    need = {r["qid"] for r in rows}
    items: dict[str, dict] = {}
    with raw_path.open() as fp:
        for line in fp:
            d = json.loads(line)
            # The full split contains an unanswerable twin under the SAME id
            # (supporting paragraphs removed) — the probe pool used only
            # answerable items, so filter here too or the twin overwrites.
            if d["id"] in need and d.get("answerable", False):
                items[d["id"]] = d
    missing = need - set(items)
    assert not missing, f"qids missing from raw snapshot: {sorted(missing)[:5]}"
    print(f"[data] resolved {len(items)} unique items")

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model, tok = lm.model, lm.tokenizer
    device = next(model.parameters()).device
    n_ctx = model.cfg.n_ctx

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_trunc = 0
    t0 = time.time()
    with out_jsonl.open("w") as out_fp, torch.no_grad():
        for r in tqdm(rows, desc="generate"):
            d = items[r["qid"]]
            ctx = render_context(d["paragraphs"], r["k"])
            user_msg = f"Context: {ctx}\n\nQuestion: {d['question']}"
            prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
            tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
            prompt_T = int(tokens.shape[1])
            assert prompt_T == r["n_prompt_tokens"], (
                f"{r['qid']} k={r['k']}: re-render {prompt_T} != "
                f"probe {r['n_prompt_tokens']} — stimulus mismatch")

            max_new = min(MAX_NEW_TOKENS, n_ctx - prompt_T)
            truncated = max_new < MAX_NEW_TOKENS
            n_trunc += truncated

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

            gold = d["answer"]
            aliases = d.get("answer_aliases", [])
            out_fp.write(json.dumps({
                "qid": r["qid"],
                "hop": r["hop"],
                "k": r["k"],
                "question": d["question"],
                "gold_answer": gold,
                "gold_aliases": aliases,
                "output": output_text,
                "prompt_tokens": prompt_T,
                "output_tokens": int(new_tokens.shape[0]),
                "max_new_tokens": max_new,
                "truncated_budget": bool(truncated),
                "n_words": len(output_text.split()),
                "regex_is_lazy": is_lazy(output_text),
                "f1": best_f1(output_text, gold, aliases),
                "grounded": grounding_hit(output_text, gold, aliases),
            }) + "\n")
            out_fp.flush()
    print(f"\n[done] {len(rows)} generations in {(time.time() - t0)/60:.1f} min "
          f"({n_trunc} budget-truncated rows)")
    print(f"[io] wrote {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
