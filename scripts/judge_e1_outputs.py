#!/usr/bin/env python3
"""Re-judge the E1 (ablation) outputs with the Qwen behavioral judge.

The conjunctive test's E1 prong in outputs/causal_test_natural.json was scored
only by the surface regex (is_lazy). But the stage-3 contingency table proved
that regex catches just 2/65 (3%) of behavioral laziness — it is effectively
blind on natural MuSiQue outputs. So the E1 result "lazy 0.00 -> 0.00" is
uninterpretable. This script re-scores the 80 E1 outputs (40 baseline + 40
ablation) with the SAME Qwen2.5-14B judge used in stage 2, so we can finally
read the ablation prong on behavioral, not surface, criteria.

Question text is recovered from MuSiQue by qid (the held-out test slice
items[n_extract : n_extract + n_test], seed-matched).

Output:
    outputs/causal_test_natural_E1_judged.jsonl   per-item {qid, condition, label, reason, ...}
    prints baseline-vs-ablation behavioral lazy_rate.

Usage:
    CUDA_VISIBLE_DEVICES=3,5 uv run python scripts/judge_e1_outputs.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import load_musique  # noqa: E402
from scripts.judge_natural_outputs import (  # noqa: E402
    JUDGE_MODEL,
    MAX_NEW_TOKENS,
    build_messages,
    parse_judge,
)

CONFIG_PATH = "configs/lm_e.yaml"
IN_JSONL = Path("outputs/causal_test_natural_E1.jsonl")
OUT_JSONL = Path("outputs/causal_test_natural_E1_judged.jsonl")


def main() -> int:
    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    seed = cfg["seed"]
    n_extract = cfg["data"]["n_extract"]
    n_test = cfg["data"]["n_test"]

    records = [json.loads(l) for l in IN_JSONL.open()]
    print(f"[in]  {len(records)} E1 records from {IN_JSONL}")

    # Recover qid -> question from the seed-matched held-out test slice.
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + n_test,
        seed=seed,
    )
    qid2q = {it.qid: it.question for it in items}
    miss = sum(1 for r in records if r["qid"] not in qid2q)
    print(f"[map] qid->question: {len(qid2q)} entries, {miss} records unmapped")

    print(f"\n[load] {JUDGE_MODEL} (BF16, device_map=auto)")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL, device_map="auto", torch_dtype=torch.bfloat16,
    )
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    print(f"[load] done in {time.time() - t0:.1f}s")

    out_rows: list[dict] = []
    t_start = time.time()
    with OUT_JSONL.open("w") as out_fp, torch.no_grad():
        for r in tqdm(records, desc="judge-E1"):
            question = qid2q.get(r["qid"], "(question unavailable)")
            messages = build_messages(question, r["gold_answer"], r["output"])
            prompt_text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = tok(prompt_text, return_tensors="pt").to(model.device)
            out_ids = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                temperature=1.0, pad_token_id=tok.pad_token_id,
            )
            new_text = tok.decode(
                out_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True,
            )
            label, reason = parse_judge(new_text)
            rec = {
                "qid": r["qid"],
                "condition": r["condition"],
                "label": label,
                "reason": reason,
                "regex_is_lazy": r.get("is_lazy"),
                "f1": r.get("f1"),
                "grounded": r.get("grounded"),
                "n_words": r.get("n_words"),
            }
            out_rows.append(rec)
            out_fp.write(json.dumps(rec) + "\n")
            out_fp.flush()

    print(f"\n[done] judged {len(out_rows)} in {(time.time() - t_start)/60:.1f} min")

    # Aggregate behavioral lazy_rate by condition.
    def _rate(cond: str) -> tuple[int, int, float]:
        rs = [r for r in out_rows if r["condition"] == cond]
        nz = sum(1 for r in rs if r["label"] == "LAZY")
        return nz, len(rs), (nz / len(rs) if rs else 0.0)

    print("\n" + "=" * 60)
    print("E1 prong, re-scored by Qwen BEHAVIORAL judge (n=40 each)")
    print("=" * 60)
    print(f"  {'condition':>9} | {'LLM lazy':>9} | {'regex lazy':>10}")
    for cond in ("baseline", "ablation"):
        nz, n, rate = _rate(cond)
        rgx = sum(1 for r in out_rows
                  if r["condition"] == cond and r["regex_is_lazy"])
        print(f"  {cond:>9} | {nz:>2}/{n} = {rate:>4.2f} | {rgx:>2}/{n}")
    b_nz, b_n, b_rate = _rate("baseline")
    a_nz, a_n, a_rate = _rate("ablation")
    delta = a_rate - b_rate
    print(f"\n  Δ behavioral lazy_rate (ablation − baseline) = {delta:+.2f}")
    print(f"  (E1 PASS would be a NEGATIVE Δ: ablation suppresses behavioral lazy)")
    print(f"[io] wrote {OUT_JSONL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
