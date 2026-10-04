"""Versioned, gold-blind development audit; never rewrites the v1 result."""
from __future__ import annotations
import argparse
import collections
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_answer_audit as io

CONFIG = Path("configs/cycle10p_answer_extractor_v2.json")


def load_config(path=CONFIG):
    c = io.read(path)
    io.authenticate(c["source_rows"], c["source_sha256"])
    for p, expected in {**c["exclude_qid_files"], **c["old_code_sha256"]}.items():
        io.authenticate(p, expected)
    return c


def build_sample(c):
    excluded = {r["qid"] for p in c["exclude_qid_files"] for r in io.rows(p)}
    pool = []
    total = unknown = 0
    for line, row in enumerate(io.rows(c["source_rows"]), 1):
        total += 1
        if row["extraction"]["status"] in ("UNCERTAIN", "UNRESOLVED"):
            unknown += 1
            if row["qid"] not in excluded:
                pool.append((line, row))
    io.require(total == c["expected_source_rows"], "source row count mismatch")
    pool.sort(key=lambda item: (item[1]["qid"], item[1]["arm"]))
    chosen = random.Random(c["seed"]).sample(pool, c["sample_size"])
    public, private = [], []
    for i, (line, row) in enumerate(chosen, 1):
        ident = f"dev{i:03d}"
        public.append({"id": ident, "question": row["question"], "response": row["response"]})
        private.append({"id": ident, "qid": row["qid"], "arm": row["arm"],
                        "source_line": line, "old_extraction": row["extraction"],
                        "output_tokens": row["output_tokens"], "gold_answer": row["gold_answer"],
                        "gold_aliases": row["gold_aliases"],
                        "inclusion_probability": c["sample_size"] / len(pool)})
    meta = {"seed": c["seed"], "source_rows": total, "old_unknown_rows": unknown,
            "eligible_pool": len(pool), "excluded_question_ids": len(excluded),
            "sample_rows": len(chosen), "independent_human_labels": False,
            "sampling": "simple random sample without replacement of eligible response records",
            "source_sha256": c["source_sha256"]}
    return public, private, meta


def sample(path=CONFIG):
    c = load_config(path)
    root = Path(c["root"])
    public, private, meta = build_sample(c)
    io.write_rows(root / "development/inputs.jsonl", public)
    io.write_rows(root / "development/private_key.jsonl", private)
    lines = []
    for row in public:
        lines.extend([row["id"], "Question: " + row["question"], "Response:",
                      row["response"], ""])
    io.immutable_text(root / "development/inputs.txt", "\n".join(lines))
    meta["artifacts"] = {p: io.sha(root / p) for p in
                         ["development/inputs.jsonl", "development/private_key.jsonl",
                          "development/inputs.txt"]}
    io.write(root / "development/sample_manifest.json", meta)
    print(io.serialize(meta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    sample(args.config)


if __name__ == "__main__":
    main()
