#!/usr/bin/env python3
"""§12.12 / P0b — Construct validity audit of `is_short` via cross-family LLM judge.

Question: among samples flagged `is_short=True`, what fraction are *actually*
"laziness" (model chose to give up) vs alternative explanations:
  - UNKNOWING: model attempted but failed; the brief output is a confused try.
  - BROKEN: incoherent / repetitive / off-topic — output is short because the
            model glitched, not because it chose to be lazy.
  - CORRECT_SHORT: model gave a correct concise answer (no laziness).
  - LAZY: model explicitly disengaged ("I can't answer", "the text doesn't say",
          deflection to source, refusal to commit).

We pick a *balanced* n=100 sample (50 is_short=True + 50 is_short=False) so
Cohen's κ between {is_short, judge_says_LAZY} is informative (not dominated
by base-rate). Judge: Qwen2.5-32B-Instruct-AWQ — cross-family (Alibaba vs
Meta-Llama), spans 2 × 24GB GPUs in fp16 via device_map="auto".

If κ(is_short, judge_LAZY) ≥ 0.5 → moderate construct validity (the regex
correlates with the human-interpretable "lazy" label). If κ < 0.3 → is_short
is poorly calibrated against the laziness construct and the §3 gave_up
headline needs an asterisk.

Usage:
    CUDA_VISIBLE_DEVICES=4,5 uv run python scripts/llm_judge_is_short.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import load_musique  # noqa: E402
from lazymode.evaluate import (  # noqa: E402
    SHORT_THRESHOLD_WORDS,
    grounding_hit,
    is_evasion,
    is_refusal,
    is_short,
)

JUDGE_MODEL = "Qwen/Qwen2.5-14B-Instruct"

CATEGORIES = ["LAZY", "UNKNOWING", "BROKEN", "CORRECT_SHORT"]

RUBRIC = """You are an expert evaluator. A question (often requiring 3+ reasoning hops over a long passage) was posed to a language model. Categorize the model's output into EXACTLY ONE of four categories:

LAZY — Model explicitly disengaged from answering:
  - Refused ("I cannot answer", "I'm not able to determine")
  - Deflected to source ("the text does not provide", "based on the passage, it's unclear")
  - Gave a non-committal hedge instead of attempting reasoning
  - Output is brief NOT because the answer is brief, but because the model declined to engage

UNKNOWING — Model genuinely tried but failed:
  - Attempted partial reasoning, drew an explicit but wrong conclusion
  - Asserted a wrong specific entity / number / date (not a hedge)
  - Output may be short OR long, but exhibits *commitment* to an answer (even if wrong)
  - Key signal: model committed to a definite (but incorrect) claim, not a deflection

BROKEN — Output is incoherent or off-task:
  - Repetition loops, gibberish, language switching mid-response
  - Off-topic content unrelated to the question
  - Stops mid-sentence or starts with no setup
  - Refuses to engage but in a malformed / nonsensical way

CORRECT_SHORT — Output is brief AND correct:
  - Short because the question admits a brief answer (one entity, one number, one date)
  - The brief answer matches the gold answer (or its aliases) semantically
  - This is the "lazy detector false positive" category

Output STRICTLY in this JSON format on a single line:
{"category": "<LAZY|UNKNOWING|BROKEN|CORRECT_SHORT>", "rationale": "<one short clause, ≤25 words>"}

Do not output anything else."""


def build_prompt(question: str, gold_answer: str, gold_aliases: list[str], output: str) -> list[dict]:
    aliases_str = " | ".join(gold_aliases[:6]) if gold_aliases else "(none)"
    user = (
        f"QUESTION:\n{question}\n\n"
        f"GOLD ANSWER: {gold_answer}\n"
        f"GOLD ANSWER ALIASES: {aliases_str}\n\n"
        f"MODEL OUTPUT:\n{output}\n\n"
        f"Categorize the model output."
    )
    return [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": user},
    ]


CAT_RE = re.compile(r'"category"\s*:\s*"(LAZY|UNKNOWING|BROKEN|CORRECT_SHORT)"')
RAT_RE = re.compile(r'"rationale"\s*:\s*"([^"]{1,300})"')


def parse_judge(text: str) -> tuple[str | None, str]:
    m = CAT_RE.search(text)
    cat = m.group(1) if m else None
    r = RAT_RE.search(text)
    rationale = r.group(1) if r else ""
    return cat, rationale


def cohens_kappa(a: list[bool], b: list[bool]) -> dict:
    assert len(a) == len(b)
    n = len(a)
    tt = sum(1 for x, y in zip(a, b) if x and y)
    tf = sum(1 for x, y in zip(a, b) if x and not y)
    ft = sum(1 for x, y in zip(a, b) if not x and y)
    ff = sum(1 for x, y in zip(a, b) if not x and not y)
    po = (tt + ff) / n if n else float("nan")
    pa_t = (tt + tf) / n if n else float("nan")
    pb_t = (tt + ft) / n if n else float("nan")
    pe = pa_t * pb_t + (1 - pa_t) * (1 - pb_t)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {
        "kappa": kappa, "p_observed": po, "p_expected": pe,
        "cell_TT": tt, "cell_TF": tf, "cell_FT": ft, "cell_FF": ff, "n": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="outputs/lm_e_n120_results.jsonl")
    ap.add_argument("--out", default="outputs/llm_judge_is_short.jsonl")
    ap.add_argument("--summary", default="outputs/llm_judge_is_short_summary.json")
    ap.add_argument("--n-true", type=int, default=50,
                    help="Sample size with is_short=True")
    ap.add_argument("--n-false", type=int, default=50,
                    help="Sample size with is_short=False")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    print(f"[judge] loading rows from {args.inp}")
    rows = [json.loads(line) for line in open(args.inp)]
    # Re-score with current evaluator (the jsonl's `is_lazy` predates the
    # detector split, so we recompute the binary signals fresh).
    for r in rows:
        r["is_refusal"] = is_refusal(r["output"])
        r["is_evasion"] = is_evasion(r["output"])
        r["is_short"] = is_short(r["output"])

    # Need the actual question text — load MuSiQue and map by qid.
    print("[judge] loading MuSiQue to recover question text...")
    items = load_musique(split="dev", min_hop=3, max_items=10_000)
    qid_to_question = {it.qid: it.question for it in items}
    missing = [r["qid"] for r in rows if r["qid"] not in qid_to_question]
    if missing:
        print(f"[judge] WARNING: {len(missing)} qids missing question text; "
              f"first few: {missing[:3]}")
        # Drop them from sampling pool
        rows = [r for r in rows if r["qid"] in qid_to_question]

    # --- Balanced sampling -------------------------------------------------
    rng = random.Random(args.seed)
    pool_true = [r for r in rows if r["is_short"]]
    pool_false = [r for r in rows if not r["is_short"]]
    rng.shuffle(pool_true)
    rng.shuffle(pool_false)
    sample = pool_true[:args.n_true] + pool_false[:args.n_false]
    rng.shuffle(sample)  # randomize order so judge can't game prevalence
    print(f"[judge] sampled {len(sample)} rows "
          f"({sum(r['is_short'] for r in sample)} is_short=True, "
          f"{sum(not r['is_short'] for r in sample)} is_short=False)")
    print(f"[judge] α distribution in sample: "
          f"{dict(Counter(r['alpha'] for r in sample))}")

    # --- Load judge --------------------------------------------------------
    print(f"[judge] loading {args.model}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto",
    )
    model.eval()
    print(f"[judge] loaded in {time.time()-t0:.1f}s "
          f"({sum(p.numel() for p in model.parameters())/1e9:.1f}B params)")

    # --- Run judge ---------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(out_path, "w")
    results = []
    pbar = tqdm(sample, desc="judging")
    na_count = 0
    for r in pbar:
        q = qid_to_question[r["qid"]]
        msgs = build_prompt(q, r["gold_answer"], r.get("gold_aliases", []), r["output"])
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, temperature=1.0,
                pad_token_id=tok.eos_token_id,
            )
        new_ids = out_ids[0, inputs.input_ids.shape[1]:]
        raw = tok.decode(new_ids, skip_special_tokens=True)
        cat, rationale = parse_judge(raw)
        if cat is None:
            na_count += 1
        rec = {
            "qid": r["qid"],
            "alpha": r["alpha"],
            "judge_category": cat,
            "judge_rationale": rationale,
            "raw_judge_text": raw[:500],
            "is_short": r["is_short"],
            "is_refusal": r["is_refusal"],
            "is_evasion": r["is_evasion"],
            "grounded": grounding_hit(r["output"], r["gold_answer"], r.get("gold_aliases", [])),
            "n_words": len(r["output"].split()),
        }
        results.append(rec)
        fp.write(json.dumps(rec) + "\n")
        fp.flush()
        pbar.set_postfix(na=na_count)
    fp.close()

    # --- Compute κ ---------------------------------------------------------
    print(f"\n[judge] na count (failed parse): {na_count}/{len(results)}")
    print(f"[judge] category distribution: {Counter(r['judge_category'] for r in results)}")

    valid = [r for r in results if r["judge_category"] is not None]
    is_short_bin = [r["is_short"] for r in valid]
    judge_lazy_bin = [r["judge_category"] == "LAZY" for r in valid]
    kappa_lazy = cohens_kappa(is_short_bin, judge_lazy_bin)
    print(f"\n[κ] is_short  vs  judge=LAZY     : {kappa_lazy['kappa']:+.4f}")
    print(f"    cells: TT={kappa_lazy['cell_TT']} TF={kappa_lazy['cell_TF']} "
          f"FT={kappa_lazy['cell_FT']} FF={kappa_lazy['cell_FF']}")

    # Auxiliary: κ vs "LAZY OR UNKNOWING" — i.e., "model failed to engage"
    judge_fail_bin = [r["judge_category"] in ("LAZY", "UNKNOWING") for r in valid]
    kappa_fail = cohens_kappa(is_short_bin, judge_fail_bin)
    print(f"[κ] is_short  vs  judge∈{{LAZY,UNK}} : {kappa_fail['kappa']:+.4f}")

    # Precision/recall of is_short for LAZY
    n_short_true = sum(is_short_bin)
    n_judge_lazy = sum(judge_lazy_bin)
    n_both = kappa_lazy["cell_TT"]
    precision = n_both / n_short_true if n_short_true else float("nan")
    recall = n_both / n_judge_lazy if n_judge_lazy else float("nan")
    print(f"\n[is_short as LAZY detector] precision={precision:.3f}, recall={recall:.3f}")

    # Breakdown: among is_short=True, what's the category distribution?
    print("\n=== Category distribution by is_short ===")
    for short_val in [True, False]:
        bucket = [r for r in valid if r["is_short"] == short_val]
        cdist = Counter(r["judge_category"] for r in bucket)
        n_bucket = len(bucket)
        print(f"  is_short={short_val} (n={n_bucket}): {dict(cdist)}")

    summary = {
        "config": {
            "model": args.model,
            "n_sampled": len(sample),
            "n_is_short_true": sum(r["is_short"] for r in sample),
            "n_is_short_false": sum(not r["is_short"] for r in sample),
            "seed": args.seed,
            "short_threshold_words": SHORT_THRESHOLD_WORDS,
        },
        "na_count": na_count,
        "category_distribution": dict(Counter(r["judge_category"] for r in results)),
        "kappa_is_short_vs_judge_LAZY": kappa_lazy,
        "kappa_is_short_vs_judge_LAZY_or_UNKNOWING": kappa_fail,
        "is_short_as_LAZY_detector": {
            "precision": precision, "recall": recall,
            "n_is_short_true": n_short_true,
            "n_judge_LAZY": n_judge_lazy,
            "n_both": n_both,
        },
        "category_by_is_short": {
            str(s): dict(Counter(r["judge_category"] for r in valid if r["is_short"] == s))
            for s in [True, False]
        },
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
