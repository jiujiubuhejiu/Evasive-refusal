#!/usr/bin/env python3
"""Score Cycle 40 IFEval generations with the official lm-eval 0.4.8 instruction checkers.

Run with a small separate env that has langdetect/immutabledict/nltk/packaging and the extracted
`lm_eval/tasks/ifeval` folder on PYTHONPATH:
  IFEVAL_SRC=/path/to/extracted python score_ifeval.py <root>
Input: outputs/rebuttal_cycle40/gen/e4b_ifeval.jsonl and capability/ifeval_docs.json (exported fields).
Output: outputs/rebuttal_cycle40/capability/ifeval_scores.jsonl
"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["IFEVAL_SRC"])
from lm_eval.tasks.ifeval.utils import process_results  # noqa: E402

root = Path(sys.argv[1])
docs = {d["qid"]: d for d in json.loads((root / "outputs/rebuttal_cycle40/capability/ifeval_docs.json").read_text())}
out = root / "outputs/rebuttal_cycle40/capability/ifeval_scores.jsonl"
with out.open("w") as fp:
    for line in (root / "outputs/rebuttal_cycle40/gen/e4b_ifeval.jsonl").open():
        g = json.loads(line)
        d = docs[g["qid"]]
        kw = [{k: v for k, v in x.items() if v is not None} for x in d["kwargs"]]
        r = process_results({"key": d["key"], "instruction_id_list": d["instruction_id_list"], "prompt": d["prompt"], "kwargs": kw}, [g["text"]])
        tag = "base" if g["direction"] is None else f"{g['direction']}|{g['alpha']:+.1f}"
        fp.write(json.dumps({"qid": g["qid"], "tag": tag, "prompt_strict": bool(r["prompt_level_strict_acc"]),
                             "prompt_loose": bool(r["prompt_level_loose_acc"])}) + "\n")
print("scored", out)
