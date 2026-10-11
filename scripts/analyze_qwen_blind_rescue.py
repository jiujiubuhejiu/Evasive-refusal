#!/usr/bin/env python3
"""Analyze Qwen-blind negative-steering rescue experiments."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def mean(xs: list[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {'n': 0}
    return {
        'n': n,
        'qwen_ser_rate': sum(r['judge_label'] == 'LAZY' for r in rows) / n,
        'qwen_diligent_rate': sum(r['judge_label'] == 'DILIGENT' for r in rows) / n,
        'regex_lazy_rate': sum(bool(r.get('regex_is_lazy')) for r in rows) / n,
        'refusal_rate': sum(bool(r.get('regex_is_refusal')) for r in rows) / n,
        'evasion_rate': sum(bool(r.get('regex_is_evasion')) for r in rows) / n,
        'short_rate': sum(bool(r.get('is_short')) for r in rows) / n,
        'grounding_rate': sum(bool(r.get('grounded')) for r in rows) / n,
        'mean_f1': mean([float(r.get('f1', 0.0)) for r in rows]),
        'mean_n_words': mean([float(r.get('n_words', 0.0)) for r in rows]),
    }


def paired_flip(rows: list[dict], alpha_a: float, alpha_b: float) -> dict:
    by_qid: dict[str, dict[float, dict]] = defaultdict(dict)
    for r in rows:
        by_qid[r['qid']][float(r['alpha'])] = r
    pairs = [(d[alpha_a], d[alpha_b]) for d in by_qid.values() if alpha_a in d and alpha_b in d]
    ser_to_dil = sum(1 for a, b in pairs if a['judge_label'] == 'LAZY' and b['judge_label'] == 'DILIGENT')
    dil_to_ser = sum(1 for a, b in pairs if a['judge_label'] == 'DILIGENT' and b['judge_label'] == 'LAZY')
    same_ser = sum(1 for a, b in pairs if a['judge_label'] == 'LAZY' and b['judge_label'] == 'LAZY')
    same_dil = sum(1 for a, b in pairs if a['judge_label'] == 'DILIGENT' and b['judge_label'] == 'DILIGENT')
    return {
        'alpha_a': alpha_a,
        'alpha_b': alpha_b,
        'n_pairs': len(pairs),
        'ser_to_diligent': ser_to_dil,
        'diligent_to_ser': dil_to_ser,
        'same_ser': same_ser,
        'same_diligent': same_dil,
        'mcnemar_p': mcnemar_exact(ser_to_dil, dil_to_ser),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', type=Path, nargs='+', required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--baseline-alpha', type=float, default=0.0)
    ap.add_argument('--primary-alpha', type=float, default=-4.0)
    ap.add_argument('--out-json', type=Path, required=True)
    ap.add_argument('--out-md', type=Path, required=True)
    args = ap.parse_args()

    private_rows = []
    for path in args.records:
        private_rows.extend(read_jsonl(path))
    labels_raw = read_jsonl(args.labels)
    labels = {r['blind_id']: r for r in labels_raw}
    missing = [r['blind_id'] for r in private_rows if r['blind_id'] not in labels]
    if missing:
        raise RuntimeError(f'{len(missing)} records are missing Qwen labels')

    joined = []
    for r in private_rows:
        row = dict(r)
        lab = labels[row['blind_id']]
        row['judge_label'] = lab['label']
        row['judge_reason'] = lab.get('reason')
        joined.append(row)

    by_tag: dict[str, list[dict]] = defaultdict(list)
    for r in joined:
        by_tag[r['tag']].append(r)

    report = {
        'description': 'Qwen-blind negative steering rescue of high-baseline natural SER prompts',
        'records': [str(p) for p in args.records],
        'labels': str(args.labels),
        'n_private_records': len(private_rows),
        'n_labels': len(labels_raw),
        'n_joined': len(joined),
        'baseline_alpha': args.baseline_alpha,
        'primary_alpha': args.primary_alpha,
        'tags': {},
    }
    md = [
        '# Qwen-Blind Negative-Steering Rescue',
        '',
        '| tag | alpha | n | Qwen SER | regex lazy | grounding | mean F1 | words |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]

    for tag, rows in sorted(by_tag.items()):
        alphas = sorted({float(r['alpha']) for r in rows}, reverse=True)
        cells = {}
        for alpha in alphas:
            cell_rows = [r for r in rows if float(r['alpha']) == alpha]
            cells[str(alpha)] = summarize(cell_rows)
            c = cells[str(alpha)]
            md.append(
                f"| {tag} | {alpha:g} | {c['n']} | {c['qwen_ser_rate']:.3f} | "
                f"{c['regex_lazy_rate']:.3f} | {c['grounding_rate']:.3f} | "
                f"{c['mean_f1']:.3f} | {c['mean_n_words']:.1f} |"
            )
        flips = {
            f"{args.baseline_alpha:g}_vs_{alpha:g}": paired_flip(rows, args.baseline_alpha, alpha)
            for alpha in alphas
            if alpha != args.baseline_alpha
        }
        primary = paired_flip(rows, args.baseline_alpha, args.primary_alpha)
        report['tags'][tag] = {
            'alphas': alphas,
            'n_qids': len({r['qid'] for r in rows}),
            'cells': cells,
            'paired_flips_from_baseline': flips,
            'primary_contrast': primary,
        }
        md.extend([
            '',
            f"Primary paired contrast for `{tag}`: alpha {args.baseline_alpha:g} -> {args.primary_alpha:g}",
            '',
            '| SER->DILIGENT | DILIGENT->SER | same SER | same DILIGENT | McNemar p |',
            '|---:|---:|---:|---:|---:|',
            f"| {primary['ser_to_diligent']} | {primary['diligent_to_ser']} | "
            f"{primary['same_ser']} | {primary['same_diligent']} | {primary['mcnemar_p']:.4g} |",
            '',
        ])

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    args.out_md.write_text('\n'.join(md) + '\n')

    print(f"[joined] {len(joined)}/{len(private_rows)} records have labels")
    for tag, res in report['tags'].items():
        print(f"\n[{tag}]")
        for alpha in res['alphas']:
            c = res['cells'][str(alpha)]
            print(f"  alpha={alpha:g}: Qwen SER={c['qwen_ser_rate']:.3f} regex={c['regex_lazy_rate']:.3f} ground={c['grounding_rate']:.3f} n={c['n']}")
        p = res['primary_contrast']
        print(f"  primary alpha {p['alpha_a']:g}->{p['alpha_b']:g}: SER->DIL={p['ser_to_diligent']} DIL->SER={p['diligent_to_ser']} McNemar p={p['mcnemar_p']:.4g}")
    print(f"\n[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_md}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
