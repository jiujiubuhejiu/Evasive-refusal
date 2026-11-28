"""Batched SER judging with the frozen legacy rubric (imported unchanged)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from lazymode.rebuttal.hf_engine import first_device, iter_batches, load_hf, run_with_backoff

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("judge_natural_outputs", _ROOT / "scripts/judge_natural_outputs.py")
_jno = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_jno)
JUDGE_SYSTEM = _jno.JUDGE_SYSTEM
build_messages = _jno.build_messages
parse_judge = _jno.parse_judge
MAX_NEW_TOKENS = _jno.MAX_NEW_TOKENS  # 96

JUDGES = {"qwen": "Qwen/Qwen2.5-14B-Instruct", "phi4": "microsoft/phi-4"}


class Judge:
    def __init__(self, name: str, max_memory: dict | None = None):
        self.name = name
        self.model, self.tok = load_hf(JUDGES[name], max_memory=max_memory)

    @torch.no_grad()
    def _run(self, batch: list[dict]) -> list[dict]:
        prompts = [self.tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
                   for r in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(first_device(self.model))
        out = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None,
                                  top_p=None, top_k=None, repetition_penalty=1.0,
                                  pad_token_id=self.tok.pad_token_id)
        texts = self.tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        res = []
        for r, t in zip(batch, texts):
            label, reason = parse_judge(t)
            res.append({"key": r["key"], "label": label, "reason": reason, "raw": t,
                        "parse_ok": not reason.startswith("parse_error"), "judge": self.name})
        return res

    def judge_rows(self, rows: list[dict], out_path: Path, token_budget: int = 48000, max_bs: int = 32):
        done = set()
        if out_path.exists():
            done = {json.loads(l)["key"] for l in out_path.open() if l.strip()}
        todo = [r for r in rows if r["key"] not in done]
        if not todo:
            return 0
        lens = [len(self.tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True)) for r in todo]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with out_path.open("a") as fp:
            for batch in iter_batches(todo, lens, token_budget, max_bs, MAX_NEW_TOKENS):
                for part in run_with_backoff(self._run, batch):
                    for rec in part:
                        fp.write(json.dumps(rec) + "\n")
                        n += 1
                fp.flush()
        return n


def rows_from_generations(gen_path: Path) -> list[dict]:
    rows = []
    for line in gen_path.open():
        g = json.loads(line)
        rows.append({"key": g["key"], "messages": build_messages(g["question"], g["answer"], g["text"])})
    return rows
