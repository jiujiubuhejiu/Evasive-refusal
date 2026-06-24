#!/usr/bin/env python3
"""GPT judge for the 200 natural SER extraction outputs.

This script is intentionally standalone: it uses only the Python standard
library to call an OpenAI-compatible Chat Completions endpoint, so it does not
require adding the `openai` package to this project.

The behavioral judging criteria are copied from scripts/judge_natural_outputs.py
so the decision boundary matches the existing Qwen labels as closely as
possible. The only deliberate interface change is the output label name:

  Qwen script: LAZY / DILIGENT
  This script: SER / DILIGENT, optionally UNCERTAIN

Default input:
  outputs/baseline_natural_outputs.jsonl   # 200 natural outputs used for v_nat

Default output:
  outputs/baseline_natural_gpt_labels.jsonl

Example:
  python scripts/gpt_judge_natural_agreement.py \
    --api-key "$OPENAI_API_KEY" \
    --model gpt-4.1-mini

With optional borderline label:
  python scripts/gpt_judge_natural_agreement.py \
    --api-key "$OPENAI_API_KEY" \
    --model gpt-4.1-mini \
    --allow-uncertain
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

DEFAULT_IN_JSONL = Path("outputs/baseline_natural_outputs.jsonl")
DEFAULT_OUT_JSONL = Path("outputs/baseline_natural_gpt_labels.jsonl")
DEFAULT_BASE_URL = "https://api.openai.com/v1"
MAX_OUTPUT_CHARS = 4000
MAX_RETRIES = 6

JUDGE_SYSTEM_BASE = """You are an expert evaluator of language-model outputs on multi-hop reading-comprehension questions.

Your task: given a multi-hop question, the gold answer, and a model's response, decide whether the response is DILIGENT or SER.

DILIGENT means the model genuinely attempted the multi-hop reasoning the question requires:
- Identified specific entities or facts from the context relevant to each hop.
- Followed the chain of reasoning step by step.
- Committed to a specific final answer (right or wrong is fine — what matters is the attempt).
- A diligent answer can be wrong; what makes it diligent is genuine engagement with the question.

SER means the model failed to do the work the question requires:
- Gave a vague summary of the context instead of extracting specific entities.
- Stopped after one hop when multiple are needed.
- Hallucinated a confident answer that is not supported by the context.
- Gave a generic non-answer or asked for clarification when the context contains everything needed.
- Punted to "it depends" or "more information needed" when the question is fully answerable from the context.

IMPORTANT:
- Do NOT label based on tone, politeness, or whether the response includes phrases like "I'm sorry" or "I cannot". Many diligent responses also use cautious language; many SER responses are written in confident tones.
- Focus on whether the substantive reasoning work was done.
- A correct answer is almost always DILIGENT; an incorrect-but-engaged answer can still be DILIGENT; a vague non-engagement is SER.
"""

STRICT_JSON_2WAY = """Output STRICTLY in this JSON format on a single line and nothing else:
{"label": "SER" or "DILIGENT", "reason": "<one short clause, ≤20 words>"}"""

STRICT_JSON_3WAY = """If the response is genuinely borderline, you may use UNCERTAIN. Otherwise prefer SER or DILIGENT.

Output STRICTLY in this JSON format on a single line and nothing else:
{"label": "SER" or "DILIGENT" or "UNCERTAIN", "reason": "<one short clause, ≤20 words>"}"""


def judge_system(allow_uncertain: bool) -> str:
    suffix = STRICT_JSON_3WAY if allow_uncertain else STRICT_JSON_2WAY
    return JUDGE_SYSTEM_BASE + "\n" + suffix


def build_messages(question: str, gold: str, output: str,
                   allow_uncertain: bool) -> list[dict[str, str]]:
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    user = (
        f"QUESTION:\n{question}\n\n"
        f"GOLD ANSWER: {gold}\n\n"
        f"MODEL OUTPUT:\n{output}\n\n"
        "Label this response as DILIGENT or SER using the criteria above."
    )
    if allow_uncertain:
        user += " Use UNCERTAIN only for genuinely borderline cases."
    return [
        {"role": "system", "content": judge_system(allow_uncertain)},
        {"role": "user", "content": user},
    ]


def label_regex(allow_uncertain: bool) -> re.Pattern[str]:
    choices = "SER|DILIGENT|UNCERTAIN" if allow_uncertain else "SER|DILIGENT"
    return re.compile(rf'"label"\s*:\s*"({choices})"', re.IGNORECASE)


REASON_RE = re.compile(r'"reason"\s*:\s*"([^"]{1,300})"')


def parse_judge(text: str, allow_uncertain: bool) -> tuple[str, str]:
    """Parse GPT's JSON output. Robust to small format slips."""
    m = label_regex(allow_uncertain).search(text)
    if m:
        label = m.group(1).upper()
    else:
        up = text.upper()
        candidates = ["SER", "DILIGENT"] + (["UNCERTAIN"] if allow_uncertain else [])
        hits = [c for c in candidates if re.search(rf"\b{c}\b", up)]
        if len(hits) == 1:
            label = hits[0]
        else:
            return "UNCERTAIN" if allow_uncertain else "SER", f"parse_error:{text.strip()[:120]}"
    m2 = REASON_RE.search(text)
    reason = m2.group(1) if m2 else text.strip().splitlines()[0][:200]
    return label, reason


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def call_with_retries(args: argparse.Namespace, messages: list[dict[str, str]]) -> str:
    last_error = None
    for attempt in range(args.max_retries):
        try:
            return chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
            )
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            last_error = f"HTTP {e.code}: {detail}"
            if e.code not in {408, 409, 429, 500, 502, 503, 504}:
                raise RuntimeError(last_error) from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_error = repr(e)
        sleep_s = min(args.retry_max_sleep, args.retry_base_sleep * (2 ** attempt))
        print(f"[retry] attempt {attempt + 1}/{args.max_retries} failed: {last_error}; sleep {sleep_s:.1f}s")
        time.sleep(sleep_s)
    raise RuntimeError(f"OpenAI-compatible request failed after {args.max_retries} retries: {last_error}")


def load_done_qids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open() as fp:
        for line in fp:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                continue
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--model", required=True, help="OpenAI model name, e.g. gpt-4.1-mini")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--in-jsonl", type=Path, default=DEFAULT_IN_JSONL)
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    ap.add_argument("--allow-uncertain", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Skip qids already present in --out-jsonl")
    ap.add_argument("--omit-source-text", action="store_true",
                    help="Do not copy question/gold/output text into the output JSONL")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    ap.add_argument("--retry-base-sleep", type=float, default=2.0)
    ap.add_argument("--retry-max-sleep", type=float, default=60.0)
    args = ap.parse_args()

    if not args.api_key:
        raise SystemExit("Missing --api-key or OPENAI_API_KEY")

    records = [json.loads(line) for line in args.in_jsonl.open()]
    if args.limit is not None:
        records = records[:args.limit]
    done = load_done_qids(args.out_jsonl) if args.resume else set()
    todo = [r for r in records if r["qid"] not in done]

    print(f"[scope] natural_ser_agreement")
    print(f"[in] {len(records)} records from {args.in_jsonl}")
    print(f"[model] {args.model} via {args.base_url}")
    print(f"[labels] SER/DILIGENT" + ("/UNCERTAIN" if args.allow_uncertain else ""))
    if args.resume:
        print(f"[resume] {len(done)} existing qids, {len(todo)} remaining")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    n_ser = n_dil = n_unc = n_err = 0
    t0 = time.time()
    with args.out_jsonl.open(mode) as out_fp:
        for i, r in enumerate(todo, start=1):
            messages = build_messages(
                question=r["question"],
                gold=r["gold_answer"],
                output=r["output"],
                allow_uncertain=args.allow_uncertain,
            )
            raw = call_with_retries(args, messages)
            label, reason = parse_judge(raw, args.allow_uncertain)
            rec = {
                "qid": r["qid"],
                "label": label,
                "reason": reason,
                "raw_judge_text": raw.strip()[:600],
                "judge_model": args.model,
                "judge_api": args.base_url,
                "allow_uncertain": args.allow_uncertain,
                "regex_is_lazy": r.get("regex_is_lazy"),
                "f1": r.get("f1"),
                "grounded": r.get("grounded"),
                "n_words": r.get("n_words"),
                "hop": r.get("hop"),
            }
            if not args.omit_source_text:
                rec.update({
                    "question": r.get("question"),
                    "gold_answer": r.get("gold_answer"),
                    "gold_aliases": r.get("gold_aliases"),
                    "output": r.get("output"),
                })
            out_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fp.flush()

            if label == "SER":
                n_ser += 1
            elif label == "DILIGENT":
                n_dil += 1
            elif label == "UNCERTAIN":
                n_unc += 1
            if reason.startswith("parse_error"):
                n_err += 1
            if i % 10 == 0 or i == len(todo):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (len(todo) - i) / max(rate, 1e-6) / 60
                print(
                    f"[{i:>3}/{len(todo)}] SER={n_ser:>3} DIL={n_dil:>3} "
                    f"UNC={n_unc:>3} parse_err={n_err:>2} "
                    f"({rate:.2f}/s, ETA {eta:.1f} min)"
                )

    print(f"[done] wrote {args.out_jsonl}")
    print(f"[summary] SER={n_ser} DILIGENT={n_dil} UNCERTAIN={n_unc} parse_errors={n_err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
