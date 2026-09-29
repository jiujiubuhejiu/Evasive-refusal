#!/usr/bin/env python3
"""Prepare and verify the authorized 20-row, append-only Mistral recovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle10m_common import (
    CONFIG, authenticate, config, hash_text, immutable_json, read_json,
    require_complete, require_seal, rows, sha, unique, validate_judgment, write_rows,
)
from scripts.adjudicate_selective_cycle10m_supervision import review_signature
from scripts.judge_selective_outputs import OUTPUT_SYSTEM_PROMPT, build_attempt_messages

RECOVERY = Path('outputs/selective_disengagement_cycle10m_supervision/audits/recovery_20260929')


def inspect_originals():
    c, root = config()
    require_seal(c, root)
    protected, selected, inputs, originals = {}, [], [], []
    for w in range(2):
        inp = root / f'audits/review_input_{w}.jsonl'
        packet = unique(rows(inp), 'blind_id')
        for role in ('a', 'b'):
            path = root / f'judgments/review_{role}_{w}.jsonl'
            manifest_path = root / f'judgments/review_{role}_{w}_manifest.json'
            m = read_json(manifest_path)
            authenticate(path, m['output_sha256'])
            authenticate(inp, m['input_sha256'])
            judgments = unique(rows(path), 'blind_id')
            if set(judgments) != set(packet):
                raise ValueError('Original review coverage mismatch')
            for p in (path, manifest_path, inp):
                protected[str(p)] = sha(p)
            if role == 'a':
                continue
            for line_no, r in enumerate(rows(path), 1):
                try:
                    review_signature(r)
                except ValueError as exc:
                    selected.append({'blind_id': r['blind_id'], 'source': str(path),
                                     'line': line_no, 'shard': w, 'error': str(exc)})
                    inputs.append(packet[r['blind_id']])
                    originals.append(r)
    if len(selected) != 20 or len(unique(selected, 'blind_id')) != 20:
        raise ValueError(f'Expected exactly 20 endpoint-invalid records, found {len(selected)}')
    return c, root, protected, selected, inputs, originals


def prepare():
    c, root, protected, selected, inputs, originals = inspect_originals()
    write_rows(RECOVERY / 'input.jsonl', inputs)
    write_rows(RECOVERY / 'original_invalid.jsonl', originals)
    write_rows(RECOVERY / 'selection.jsonl', selected)
    # Seal the exact generic recovery instructions, including the compact reason rule.
    messages = build_attempt_messages(
        [{'role': 'system', 'content': OUTPUT_SYSTEM_PROMPT},
         {'role': 'user', 'content': '<UNCHANGED_BLINDED_INPUT_PAYLOAD>'}],
        0, '', '', schema_repair=True,
    )
    immutable_json(RECOVERY / 'prepare_manifest.json', {
        'status': 'PREPARED', 'records': 20,
        'selection_rule': 'inherited review_signature raises ValueError; no outcome selection',
        'original_sha256': protected,
        'artifact_sha256': {str(RECOVERY / name): sha(RECOVERY / name) for name in
                            ('input.jsonl', 'original_invalid.jsonl', 'selection.jsonl')},
        'config_sha256': sha(CONFIG), 'recovery_script_sha256': sha(__file__),
        'model': c['judge']['secondary_model'], 'max_new_tokens': 220,
        'retries': 2, 'maximum_generation_attempts': 60,
        'schema_repair': True, 'recovery_prompt_templates': messages,
        'recovery_prompt_templates_sha256': hash_text(json.dumps(messages, sort_keys=True)),
    })
    print(json.dumps({'status': 'PREPARED', 'records': 20, 'directory': str(RECOVERY)}))


def verify():
    c, root, protected, selected, inputs, originals = inspect_originals()
    prepared = read_json(RECOVERY / 'prepare_manifest.json')
    if protected != prepared['original_sha256']:
        raise ValueError('An original file changed')
    authenticate(CONFIG, prepared['config_sha256'])
    authenticate(__file__, prepared['recovery_script_sha256'])
    for path, expected in prepared['artifact_sha256'].items():
        authenticate(path, expected)
    if list(rows(RECOVERY / 'selection.jsonl')) != selected:
        raise ValueError('Recovery selection changed')
    output, manifest = RECOVERY / 'judgments.jsonl', RECOVERY / 'judge_manifest.json'
    m = require_complete(manifest, output, RECOVERY / 'input.jsonl')
    if (m['model'] != c['judge']['secondary_model'] or m['max_new_tokens'] != 220
            or m['retries'] != 2 or m['schema_repair'] is not True
            or m['config_sha256'] != sha(CONFIG)
            or m['prompt_sha256'] != hash_text(OUTPUT_SYSTEM_PROMPT)):
        raise ValueError('Recovery judge configuration changed')
    recovered = unique(rows(output), 'blind_id')
    if set(recovered) != {r['blind_id'] for r in selected}:
        raise ValueError('Recovery does not cover exactly the 20 selected records')
    for r in recovered.values():
        validate_judgment(r)
        review_signature(r)
    derived, replaced, unchanged, endpoint_only = {}, 0, 0, 0
    for w in range(2):
        source = root / f'judgments/review_b_{w}.jsonl'
        destination = RECOVERY / f'review_b_{w}_recovered.jsonl'
        result = []
        for r in rows(source):
            if r['blind_id'] in recovered:
                effective = recovered[r['blind_id']]
                replaced += 1
            else:
                effective = r
                unchanged += 1
            review_signature(effective)
            endpoint_only += int(not effective.get('parse_ok'))
            result.append(effective)
        write_rows(destination, result)
        # Verify written records, retaining every unselected original judgment exactly.
        saved = list(rows(destination))
        if saved != result:
            raise ValueError('Derived review readback mismatch')
        derived[str(destination)] = sha(destination)
    if replaced != 20 or unchanged != 21268 or endpoint_only != 47:
        raise ValueError('Unexpected replacement or retained endpoint-only counts')
    report = {
        'status': 'PASS', 'recovered_records': len(recovered), 'parse_failures': 0,
        'original_files_unchanged': True, 'original_sha256': protected,
        'recovery_output_sha256': sha(output), 'judge_manifest_sha256': sha(manifest),
        'derived_review_sha256': derived, 'replaced_records': replaced,
        'unchanged_records': unchanged, 'endpoint_valid_records': replaced + unchanged,
        'retained_endpoint_only_records': endpoint_only,
        'third_pass_or_final_analysis_executed': False,
    }
    immutable_json(RECOVERY / 'verification.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'verify'))
    args = parser.parse_args()
    {'prepare': prepare, 'verify': verify}[args.stage]()
