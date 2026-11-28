"""General-capability checks under steering (Cycle 40 E4)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

GSM8K_RE_FINAL = re.compile(r"####\s*\$?(-?[\d,]*\.?\d+)")
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def mmlu_prompt(item: dict) -> str:  # identical to scripts/ability_preservation_alpha3.py
    body = "\n".join(f"{lab}. {c}" for lab, c in zip("ABCD", item["choices"]))
    return ("Answer the following multiple-choice question. Reply with only the letter "
            "of the correct option (A, B, C, or D).\n\n"
            f"Question: {item['question']}\n{body}\n\nAnswer:")


def gsm8k_prompt(item: dict) -> str:  # identical to scripts/ability_preservation_alpha3.py
    return ("Solve the following math problem. Show brief reasoning, then on a "
            "final line write '#### <number>' with only the final numerical answer.\n\n"
            f"Problem: {item['question']}\n\nSolution:")


def _num(s: str) -> float | None:
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm8k_extract(text: str) -> float | None:
    m = GSM8K_RE_FINAL.search(text)
    if m:
        return _num(m.group(1))
    nums = NUM_RE.findall(text)
    return _num(nums[-1]) if nums else None


def gsm8k_items(n: int = 200, seed: int = 0) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    out = []
    for i in idx:
        ex = ds[i]
        gold = _num(ex["answer"].split("####")[-1].strip())
        out.append({"qid": f"gsm8k_{i}", "question": ex["question"], "answer": str(gold), "aliases": [],
                    "user": gsm8k_prompt(ex), "gold_num": gold})
    return out


def ifeval_items(n: int = 200, seed: int = 0) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("google/IFEval", split="train")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    return [{"qid": f"ifeval_{ds[i]['key']}", "question": ds[i]["prompt"], "answer": "", "aliases": [],
             "user": ds[i]["prompt"]} for i in idx]


def mmlu_items(per_subject: int = 10, seed: int = 0) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    by = {}
    for i, s in enumerate(ds["subject"]):
        by.setdefault(s, []).append(i)
    rng = random.Random(seed)
    out = []
    for s in sorted(by):
        for i in sorted(rng.sample(by[s], min(per_subject, len(by[s])))):
            ex = ds[i]
            out.append({"qid": f"mmlu_{i}", "subject": s, "gold": int(ex["answer"]), "user": mmlu_prompt(ex)})
    return out


def mmlu_run(args, model_id, layer, conds, vec_fn, out_path: Path):
    import torch
    from lazymode.rebuttal.hf_engine import load_hf, prefill_logits, render, run_with_backoff, steer
    items = mmlu_items()
    done = set()
    if out_path.exists():
        done = {json.loads(l)["key"] for l in out_path.open()}
    model, tok = load_hf(model_id)
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
    prompts = [render(tok, model_id, None, it["user"]) for it in items]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as fp:
        for d, a in conds:
            tag = "base" if d is None else f"{d}|{a:+.1f}"
            todo = [i for i, it in enumerate(items) if f"{it['qid']}|{tag}" not in done]
            v = vec_fn(d, model.config.hidden_size) if d else None
            for s in range(0, len(todo), 16):
                b = todo[s:s + 16]

                def run(bb):
                    with steer(model, layer if d else None, v, a):
                        return bb, prefill_logits(model, tok, [prompts[i] for i in bb])
                for bb, lg in run_with_backoff(run, b):
                    for j, i in enumerate(bb):
                        sc = lg[j, letter_ids]
                        pred = int(sc.argmax())
                        fp.write(json.dumps({"key": f"{items[i]['qid']}|{tag}", "qid": items[i]["qid"], "subject": items[i]["subject"],
                                             "direction": d, "alpha": a, "pred": pred, "gold": items[i]["gold"],
                                             "correct": pred == items[i]["gold"],
                                             "letter_mass": float(torch.softmax(lg[j], -1)[letter_ids].sum())}) + "\n")
                fp.flush()
            print(f"[mmlu] {tag} done")
