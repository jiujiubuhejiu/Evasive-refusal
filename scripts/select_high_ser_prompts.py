#!/usr/bin/env python3
"""Select held-out prompts with high baseline Qwen SER labels for rescue tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--alpha', type=float, default=0.0)
    ap.add_argument('--max-qids', type=int, default=30)
    ap.add_argument('--exclude-regex-lazy', action='store_true')
    ap.add_argument('--out-qids', type=Path, required=True)
    ap.add_argument('--out-json', type=Path, required=True)
    args = ap.parse_args()

    records = read_jsonl(args.records)
    labels = {r['blind_id']: r for r in read_jsonl(args.labels)}
    rows = []
    for r in records:
        if args.tag is not None and r.get('tag') != args.tag:
            continue
        if float(r.get('alpha')) != args.alpha:
            continue
        lab = labels.get(r['blind_id'])
        if lab is None:
            continue
        row = dict(r)
        row['judge_label'] = lab['label']
        row['judge_reason'] = lab.get('reason')
        rows.append(row)

    lazy_rows = [r for r in rows if r['judge_label'] == 'LAZY']
    if args.exclude_regex_lazy:
        lazy_rows = [r for r in lazy_rows if not bool(r.get('regex_is_lazy'))]
    selected = lazy_rows[:args.max_qids]

    args.out_qids.parent.mkdir(parents=True, exist_ok=True)
    args.out_qids.write_text('\n'.join(r['qid'] for r in selected) + ('\n' if selected else ''))
    summary = {
        'records': str(args.records),
        'labels': str(args.labels),
        'tag': args.tag,
        'alpha': args.alpha,
        'n_screened': len(rows),
        'n_qwen_lazy': sum(r['judge_label'] == 'LAZY' for r in rows),
        'baseline_ser_rate': sum(r['judge_label'] == 'LAZY' for r in rows) / max(len(rows), 1),
        'exclude_regex_lazy': args.exclude_regex_lazy,
        'n_selected': len(selected),
        'selected_qids': [r['qid'] for r in selected],
        'selected': [
            {
                'qid': r['qid'],
                'hop': r.get('hop'),
                'question': r.get('question'),
                'gold_answer': r.get('gold_answer'),
                'regex_is_lazy': bool(r.get('regex_is_lazy')),
                'grounded': bool(r.get('grounded')),
                'f1': float(r.get('f1', 0.0)),
                'n_words': int(r.get('n_words', 0)),
            }
            for r in selected
        ],
    }
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(f"[screen] rows={len(rows)} Qwen_SER={summary['n_qwen_lazy']} rate={summary['baseline_ser_rate']:.3f}")
    print(f"[select] selected={len(selected)} -> {args.out_qids}")
    print(f"[io] wrote {args.out_json}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
