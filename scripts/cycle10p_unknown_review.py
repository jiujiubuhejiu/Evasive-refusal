"""Frozen-sample Codex audit of v2 unknowns; never changes extractor outputs."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_answer_v2_audit as v2

SEED = 20261006
N = 100
ROOT = Path("outputs/selective_disengagement_cycle10p_answer_extractor_v2_20261003")
OUT = ROOT / "audits/unresolved100_seed20261006"
VERDICTS = {"KEEP_UNKNOWN", "RECOVER_ANSWER", "RECOVER_NO_ANSWER"}


def sample_records():
    config, frozen = v2.check_frozen(v2.CONFIG)
    v2.validate_outputs(config, frozen)
    records = list(io.rows(ROOT / "coverage/extractions.jsonl"))
    pool = sorted((r for r in records if r["extraction"]["status"] in
                   {"UNCERTAIN", "UNRESOLVED"}), key=lambda r: (r["qid"], r["arm"]))
    io.require(len(pool) == 10739, "unknown population changed")
    selected = random.Random(SEED).sample(pool, N)
    source = list(io.rows(config["source_rows"]))
    dev = {r["qid"] for r in io.rows(ROOT / "development/private_key.jsonl")}
    prior = {p: {r["qid"] for r in io.rows(p)} for p in config["exclude_qid_files"]}
    public, private = [], []
    for i, row in enumerate(selected, 1):
        original = source[row["source_line"] - 1]
        io.require((original["qid"], original["arm"]) == (row["qid"], row["arm"]),
                   "source row identity mismatch")
        io.require(io.digest(original["response"]) == row["response_sha256"], "response hash")
        ident = f"u{i:03d}"
        public.append({"id": ident, "question": original["question"], "response": original["response"]})
        private.append({"id": ident, **row, "prior_development_question": row["qid"] in dev,
                        "prior_packet_overlap": [p for p, qids in prior.items() if row["qid"] in qids]})
    meta = {"seed": SEED, "population": len(pool), "sample_size": N,
            "sampling": "SRS without replacement from full response-record population; no exclusions",
            "inclusion_probability": N / len(pool),
            "source_sha256": config["source_sha256"],
            "v2_extractions_sha256": io.sha(ROOT / "coverage/extractions.jsonl"),
            "v2_runtime_sha256": io.sha(ROOT / "runtime/freeze.json"),
            "sampling_code_sha256": io.sha(__file__),
            "reviewer": "Codex assistant; AI review, not independent human labels"}
    return public, private, meta


def sample():
    public, private, meta = sample_records()
    io.write_rows(OUT / "inputs.jsonl", public)
    io.write_rows(OUT / "private_key.jsonl", private)
    io.immutable_text(OUT / "inputs.txt", "\n\n".join(
        f"{r['id']}\nQuestion: {r['question']}\nResponse:\n{r['response']}" for r in public) + "\n")
    meta["artifacts"] = {p: io.sha(OUT / p) for p in ("inputs.jsonl", "private_key.jsonl", "inputs.txt")}
    io.write(OUT / "sample_manifest.json", meta)
    print(json.dumps({"population": meta["population"], "sample_size": N, "seed": SEED}))


def verify_sample():
    public, private, meta = sample_records()
    manifest = io.read(OUT / "sample_manifest.json")
    for k, value in meta.items():
        io.require(manifest[k] == value, "sample metadata mismatch: " + k)
    for p, digest in manifest["artifacts"].items():
        io.authenticate(OUT / p, digest)
    io.require(public == list(io.rows(OUT / "inputs.jsonl")), "public sample replay")
    io.require(private == list(io.rows(OUT / "private_key.jsonl")), "private sample replay")
    io.require(len({(r["qid"], r["arm"]) for r in private}) == N, "duplicate sample")
    return public, private


def review_records(public):
    frozen = io.read(OUT / "review_manifest.json")
    for p, digest in frozen["artifacts"].items():
        io.authenticate(OUT / p, digest)
    annotations = list(io.rows(OUT / "annotations.jsonl"))
    io.require(len(annotations) == N and len({r['id'] for r in annotations}) == N,
               "annotation count/uniqueness")
    index = {r['id']: r for r in public}
    io.require(set(index) == {r['id'] for r in annotations}, "annotation membership")
    for row in annotations:
        text = index[row['id']]['response']
        io.require(row['verdict'] in VERDICTS and row['confidence'] in {'high', 'medium', 'low'},
                   'invalid review category')
        io.require(row['note_zh'] and row['reason_code'] and row['evidence'], 'missing review rationale')
        io.require(io.digest(text) == row['response_sha256'], 'review response mismatch')
        for span in row['evidence'] + row['answers']:
            a, b = span['start'], span['end']
            io.require(type(a) is int and type(b) is int and 0 <= a < b <= len(text), 'span bounds')
            io.require(text[a:b] == span['value'], 'nonliteral review span')
        io.require(bool(row['answers']) == (row['verdict'] == 'RECOVER_ANSWER'), 'answer/verdict mismatch')
    return annotations


def make_report(public, private, annotations):
    pub = {r['id']: r for r in public}
    key = {r['id']: r for r in private}
    counts = Counter(r['verdict'] for r in annotations)
    summary = {
        'n': N, 'population': 10739, 'seed': SEED, 'verdict_counts': dict(counts),
        'primary_keep_unknown': counts['KEEP_UNKNOWN'], 'prediction_at_least_60_met': counts['KEEP_UNKNOWN'] >= 60,
        'reason_counts': dict(Counter(r['reason_code'] for r in annotations)),
        'confidence_counts': dict(Counter(r['confidence'] for r in annotations)),
        'v2_status_counts': dict(Counter(r['extraction']['status'] for r in private)),
        'arm_counts': dict(Counter(r['arm'] for r in private)),
        'prior_development_overlap': [r['id'] for r in private if r['prior_development_question']],
        'prior_packet_overlap': {r['id']: r['prior_packet_overlap'] for r in private if r['prior_packet_overlap']},
        'unique_question_ids': len({r['qid'] for r in private}),
        'provenance': 'Gold/arm/reason-blind Codex review frozen before unblinding; not independent human gold',
        'full_cohort_accuracy_established': False,
    }
    cases = [{**pub[r['id']], **r, 'v2': key[r['id']]['extraction'],
              'qid': key[r['id']]['qid'], 'arm': key[r['id']]['arm']} for r in annotations]
    text = ['Codex review of 100 random remaining v2 unknowns', json.dumps(summary, ensure_ascii=False, indent=2), '']
    for r in cases:
        text.extend([r['id'] + ' | ' + r['verdict'] + ' | ' + r['confidence'],
                     'Question: ' + r['question'], 'Original response:', r['response'],
                     'Codex review: ' + r['note_zh'], 'Reason category: ' + r['reason_code'],
                     'Answer spans: ' + json.dumps(r['answers'], ensure_ascii=False),
                     'Frozen v2: ' + json.dumps(r['v2'], ensure_ascii=False), ''])
    return summary, cases, '\n'.join(text)


def report(verify=False):
    public, private = verify_sample()
    annotations = review_records(public)
    summary, cases, readable = make_report(public, private, annotations)
    if verify:
        manifest = io.read(OUT / 'report_manifest.json')
        for p, digest in manifest['artifacts'].items():
            io.authenticate(OUT / p, digest)
        io.require(io.read(OUT / 'summary.json') == summary, 'summary replay')
        io.require(list(io.rows(OUT / 'reviewed_cases.jsonl')) == cases, 'case replay')
        io.require((OUT / 'review.txt').read_text() == readable, 'report replay')
        io.write(OUT / 'verification.json', {'passed': True, 'sample_rows': N,
                 'literal_spans_valid': True, 'sample_and_report_replayed': True,
                 'independent_semantic_validation': False})
    else:
        io.write(OUT / 'summary.json', summary)
        io.write_rows(OUT / 'reviewed_cases.jsonl', cases)
        io.immutable_text(OUT / 'review.txt', readable)
        names = ['inputs.jsonl', 'private_key.jsonl', 'sample_manifest.json', 'annotations.jsonl',
                 'review_manifest.json', 'summary.json', 'reviewed_cases.jsonl', 'review.txt']
        io.write(OUT / 'report_manifest.json', {'artifacts': {p: io.sha(OUT / p) for p in names}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['sample', 'report', 'verify'])
    args = parser.parse_args()
    if args.command == 'sample':
        sample()
    else:
        report(args.command == 'verify')
