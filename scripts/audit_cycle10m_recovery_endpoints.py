#!/usr/bin/env python3
"""Audit the inherited endpoint rule without relaxing the full-schema recovery gate."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import copy
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.recover_cycle10m_review import RECOVERY, inspect_originals
from scripts.cycle10m_common import (
    CONFIG, authenticate, hash_text, immutable_json, read_json, rows, sha,
    unique, validate_judgment,
)
from scripts.adjudicate_selective_cycle10m_supervision import review_signature
from scripts.judge_selective_outputs import OUTPUT_SYSTEM_PROMPT, validate_output_judgment


def audit():
    c, root, protected, selected, _, _ = inspect_originals()
    prepared = read_json(RECOVERY / 'prepare_manifest.json')
    if protected != prepared['original_sha256']:
        raise ValueError('Original files changed')
    authenticate(CONFIG, prepared['config_sha256'])
    authenticate('scripts/recover_cycle10m_review.py', prepared['recovery_script_sha256'])
    for p, h in prepared['artifact_sha256'].items():
        authenticate(p, h)
    if list(rows(RECOVERY / 'selection.jsonl')) != selected:
        raise ValueError('Selection changed')
    output = RECOVERY / 'judgments.jsonl'
    manifest = RECOVERY / 'judge_manifest.json'
    m = read_json(manifest)
    authenticate(output, m['output_sha256'])
    authenticate(RECOVERY / 'input.jsonl', m['input_sha256'])
    if (m['status'] not in {'COMPLETE', 'NEEDS_REVIEW'} or m['missing_records'] != 0
            or m['completed_records'] != 20 or m['expected_records'] != 20
            or m['model'] != c['judge']['secondary_model'] or m['max_new_tokens'] != 220
            or m['schema_repair'] is not True or m['retries'] != 2
            or m['config_sha256'] != sha(CONFIG)
            or m['prompt_sha256'] != hash_text(OUTPUT_SYSTEM_PROMPT)):
        raise ValueError('Incomplete recovery or changed judge contract')
    repaired = unique(rows(output), 'blind_id')
    if set(repaired) != {r['blind_id'] for r in selected}:
        raise ValueError('Unexpected recovery IDs')
    first_pass_schema_invalid = sum(not r.get('parse_ok') for r in repaired.values())
    first_pass_unreadable = set()
    for bid, r in repaired.items():
        try:
            review_signature(r)
        except ValueError:
            first_pass_unreadable.add(bid)
    extension = {}
    syntax_repaired = []
    if first_pass_unreadable:
        ep = read_json(RECOVERY / 'extension_prepare_manifest.json')
        for p, h in ep['artifact_sha256'].items():
            authenticate(p, h)
        econfig = RECOVERY / 'extension_config.yaml'
        ec = yaml.safe_load(econfig.read_text())
        expected = copy.deepcopy(c)
        expected['judge']['max_new_tokens'] = 660
        if ec != expected:
            raise ValueError('Extension changed more than the stop length')
        em = read_json(RECOVERY / 'extension_judge_manifest.json')
        extension_output = RECOVERY / 'extension_judgments.jsonl'
        authenticate(extension_output, em['output_sha256'])
        authenticate(RECOVERY / 'extension_input.jsonl', em['input_sha256'])
        extension_inputs = unique(rows(RECOVERY / 'extension_input.jsonl'), 'blind_id')
        original_inputs = unique(rows(RECOVERY / 'input.jsonl'), 'blind_id')
        extension = unique(rows(extension_output), 'blind_id')
        if (set(extension) != first_pass_unreadable or set(extension_inputs) != first_pass_unreadable
                or em['missing_records'] != 0 or em['model'] != m['model']
                or em['completed_records'] != len(extension) or em['expected_records'] != len(extension)
                or em['status'] not in {'COMPLETE', 'NEEDS_REVIEW'}
                or em['config_sha256'] != sha(econfig) or em['max_new_tokens'] != 660
                or em['schema_repair'] is not True or em['retries'] != 0
                or em['prompt_sha256'] != m['prompt_sha256']):
            raise ValueError('Extension coverage/configuration mismatch')
        attempts = sum(len(r['parse_errors']) + int(bool(r.get('parse_ok'))) for r in repaired.values())
        if attempts + len(extension) > 60 or attempts * 220 + len(extension) * 660 > 13200:
            raise ValueError('Recovery exceeds original total inference cap')
        for bid, r in extension.items():
            if extension_inputs[bid] != original_inputs[bid]:
                raise ValueError('Extension input changed')
            if not r['raw_judge_text'].startswith(repaired[bid]['raw_judge_text']):
                raise ValueError('Extension changed the already generated judgment prefix')
            try:
                review_signature(r)
            except ValueError:
                # A complete final string with just the terminal object brace absent.
                # Preserve the actual model output; add no field or string content.
                raw = r['raw_judge_text']
                if not raw.startswith('{') or not raw.endswith('"'):
                    raise ValueError('Not a sole missing-terminal-object-brace case')
                def reject_duplicates(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise ValueError('Duplicate JSON key')
                        result[key] = value
                    return result
                value = json.loads(raw + '}', object_pairs_hook=reject_duplicates)
                normalized = validate_output_judgment(value)
                fixed = {
                    **r, **normalized, 'parse_ok': True, 'raw_judge_text': raw + '}',
                    'format_recovery': {
                        'operation': 'append exactly one terminal object brace',
                        'generated_raw_judge_text': raw, 'generated_parse_ok': r['parse_ok'],
                        'source': str(extension_output), 'source_sha256': sha(extension_output),
                    },
                }
                # Never let normalization change any generated value in this repair.
                if any(value[k] != fixed[k] for k in normalized):
                    raise ValueError('Brace recovery would change a field value')
                review_signature(fixed)
                extension[bid] = fixed
                syntax_repaired.append(bid)
        repaired.update(extension)
    schema_invalid = []
    for bid, r in repaired.items():
        if r['judge'] != 'secondary' or r['judge_model'] != m['model']:
            raise ValueError('Recovery record model/role mismatch')
        review_signature(r)  # Exact frozen endpoint rule; no JSON/label repairs.
        if r.get('parse_ok'):
            validate_judgment(r)
        else:
            schema_invalid.append({'blind_id': bid, 'parse_errors': r['parse_errors']})
    if first_pass_schema_invalid != m['parse_failures']:
        raise ValueError('Manifest parse-failure count differs')
    replaced, unchanged, derived = 0, 0, {}
    for w in range(2):
        source = root / f'judgments/review_b_{w}.jsonl'
        destination = RECOVERY / f'review_b_{w}_recovered.jsonl'
        result = []
        for line in source.read_bytes().splitlines(keepends=True):
            r = json.loads(line)
            if r['blind_id'] in repaired:
                effective = repaired[r['blind_id']]
                result.append((json.dumps(effective, ensure_ascii=False, sort_keys=True) + '\n').encode())
                replaced += 1
            else:
                effective = r
                result.append(line)  # Preserve unselected records byte-for-byte.
                unchanged += 1
            review_signature(effective)
        data = b''.join(result)
        if destination.exists():
            if destination.read_bytes() != data:
                raise ValueError('Existing derived review differs')
        else:
            with destination.open('xb') as f:
                f.write(data)
        if destination.read_bytes() != data:
            raise ValueError('Derived review readback mismatch')
        derived[str(destination)] = sha(destination)
    if (replaced, unchanged) != (20, 21268):
        raise ValueError('Unexpected replacement counts')
    for p, h in protected.items():
        authenticate(p, h)
    report = {
        'status': 'ENDPOINT_PASS_WITH_SCHEMA_LIMITATIONS' if schema_invalid else 'PASS',
        'full_schema_gate_passed': not schema_invalid,
        'original_220_token_recovery_schema_gate_passed': first_pass_schema_invalid == 0,
        'first_pass_unreadable_records': len(first_pass_unreadable),
        'extended_records': len(extension),
        'extension_preserves_complete_generated_prefix': bool(extension),
        'terminal_brace_repaired_records': syntax_repaired,
        'full_schema_valid_recovery_records': 20 - len(schema_invalid),
        'endpoint_valid_recovery_records': 20, 'endpoint_invalid_recovery_records': 0,
        'schema_invalid_recovery_records': schema_invalid,
        'all_b_endpoint_valid_records': replaced + unchanged,
        'replaced_records_in_derived_views': replaced,
        'unselected_records_preserved_byte_for_byte': unchanged,
        'original_files_unchanged': True, 'original_sha256': protected,
        'derived_review_sha256': derived, 'recovery_output_sha256': sha(output),
        'judge_manifest_sha256': sha(manifest), 'audit_script_sha256': sha(__file__),
        'extension_output_sha256': sha(RECOVERY / 'extension_judgments.jsonl') if extension else None,
        'third_pass_or_final_analysis_executed': False,
    }
    immutable_json(RECOVERY / 'endpoint_verification.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    audit()
