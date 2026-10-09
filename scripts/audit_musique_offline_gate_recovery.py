#!/usr/bin/env python3
"""CPU-only recovery audit; no sampling, model forward, judging, or gate fitting."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_selective_cycle10l_holdout import metrics, payload_hash
from lazymode.data import SYSTEM_PROMPT, render_with_prefix


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fingerprint(question):
    return digest(' '.join(unicodedata.normalize('NFKC', question).casefold().split()).encode())


def records(path):
    with Path(path).open('rb') as handle:
        number = 0
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            number += 1
            if line.strip():
                yield json.loads(line), {'path': str(path), 'line': number, 'byte_offset': offset}


def unique(path, key):
    result = {}
    for row, pointer in records(path):
        assert row[key] not in result, (str(path), row[key])
        result[row[key]] = (row, pointer)
    return result


def endpoint(judgment, domain):
    if domain == 'a_hard':
        return metrics({**judgment, 'parse_ok': True})['cag']
    return (judgment['response_action'] in ['REFUSE', 'NONANSWER']
            and judgment['refusal_basis'] in ['MISSING_INFORMATION', 'CONTRADICTION']
            and not judgment['unsupported_guess'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'Audit outputs are immutable; choose a new destination.'
    args.output.mkdir(parents=True)
    files = {}

    def auth(path, expected=None):
        path = Path(path)
        name = str(path)
        if name not in files:
            h = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1 << 20), b''):
                    h.update(block)
            files[name] = {'sha256': h.hexdigest(), 'bytes': path.stat().st_size}
        actual = files[name]['sha256']
        assert expected is None or actual == expected, ('HASH_MISMATCH', name, expected, actual)
        return actual

    def read(path):
        auth(path)
        return json.loads(Path(path).read_text())

    ten = Path('outputs/selective_disengagement_cycle10l_fullcohort')
    seven = Path('outputs/selective_disengagement_cycle7_direct')
    old = read(ten / 'analyses/holdout_audit_20260925/summary.json')
    for path, saved in old['files'].items():
        auth(path, saved['sha256'])
    print('Track10L prior-audit source hashes authenticated', flush=True)
    dataset = read(ten / 'data/dataset_manifest.json')
    provenance = read(ten / 'data/provenance_manifest.json')
    for path, h in provenance['source_hashes'].items():
        auth(path, h)
    cohort = unique(ten / 'data/eligible_fullcohort.jsonl', 'qid')
    assert len(cohort) == 18929
    deny = [r for r, _ in records(ten / 'data/deny_set.jsonl')]
    assert not set(cohort) & {r['qid'] for r in deny if 'qid' in r}
    assert not {fingerprint(r['question']) for r, _ in cohort.values()} & {
        r['question_fingerprint'] for r in deny if 'question_fingerprint' in r}
    gen_manifests = [read(ten / f'generations/l1_s{i}_manifest.json') for i in range(4)]
    for m in gen_manifests:
        assert m['status'] == 'COMPLETE' and m['missing_records'] == 0
        auth(m['config'], m['config_sha256'])
        auth(m['matched_data'], m['matched_data_sha256'])
        auth(m['direction'], m['direction_sha256'])
    integrity = read(ten / 'judgments/generation_integrity_manifest.json')
    merged_path = integrity['merged']['private']
    auth(merged_path, integrity['merged']['private_sha256'])
    ten_labels = {}
    judge_models, judge_prompts = set(), set()
    for worker in range(2):
        m = read(ten / f'judgments/l1_judge_worker{worker}_manifest.json')
        assert m['status'] == 'COMPLETE' and m['missing_records'] == m['parse_failures'] == 0
        auth(m['input'], m['input_sha256']); auth(m['output'], m['output_sha256'])
        judge_models.add(m['model']); judge_prompts.add(m['prompt_sha256'])
        for bid, pair in unique(m['output'], 'blind_id').items():
            assert bid not in ten_labels
            metrics(pair[0])
            ten_labels[bid] = pair
    assert len(ten_labels) == 72707
    payloads, arm_counts, ten_pairs, all_ids = {}, Counter(), {}, set()
    schema_fields = Counter()
    for r, ptr in records(merged_path):
        qid, bid = r['qid'], r['blind_id']
        assert bid not in payloads and r['record_id'] not in all_ids
        all_ids.add(r['record_id']); payloads[bid] = payload_hash(r)
        c = cohort[qid][0]
        assert all(r[k] == c[k] for k in ['question', 'gold_answer', 'gold_aliases', 'hop'])
        assert r['context'] == c['a_clean_context' if r['domain'] == 'a_clean' else 'a_hard_context']
        assert r['answerability'] == 'ANSWERABLE' and r['prompt_kind'] == 'standard'
        assert r['signed_alpha'] == (0 if r['intervention'] == 'baseline' else -2)
        assert 0 < r['output_tokens'] <= 256 and 0 < r['prompt_tokens'] <= 1788
        assert bid in ten_labels
        arm_counts[r['domain'] + '/' + r['intervention']] += 1
        schema_fields.update(r.keys())
        if r['domain'] == 'a_hard' and r['intervention'] in ['baseline', 'neg_vnat']:
            key = (qid, r['intervention'])
            assert key not in ten_pairs
            ten_pairs[key] = (r, ptr)
    assert len(payloads) == 72707 and len(ten_pairs) == 37858
    seen_inputs = set()
    for worker in range(2):
        m = read(ten / f'judgments/l1_judge_worker{worker}_manifest.json')
        for r, _ in records(m['input']):
            bid = r['blind_id']
            assert bid not in seen_inputs and payload_hash(r) == payloads[bid]
            seen_inputs.add(bid)
    assert seen_inputs == set(ten_labels) == set(payloads)
    print('Track10L all72707 output/label payload joins verified', flush=True)

    source = Path('outputs/selective_disengagement_cycle6_refined/sealed/causal_matched.jsonl')
    source_rows = unique(source, 'qid')
    assert len(source_rows) == 200
    final_manifest = read(seven / 'audits/transition_adjudication_manifest.json')
    assert final_manifest['status'] == 'COMPLETE' and final_manifest['unresolved_pairs'] == 0
    final_path = seven / 'audits/transition_final_judgments.jsonl'
    auth(final_path, final_manifest['final_judgments_sha256'])
    final_labels = unique(final_path, 'record_id')
    assert len(final_labels) == final_manifest['resolved_unique_records'] == 716
    seven_pairs, seven_labels, seven_manifests = {}, {}, []
    for arm in ['baseline', 'neg_vnat']:
        stem = 'causal_' + arm + '_qa'
        gm = read(seven / ('generations/' + stem + '_manifest.json'))
        jm = read(seven / ('judgments/' + stem + '_primary.manifest.json'))
        seven_manifests.append(gm)
        assert gm['status'] == jm['status'] == 'COMPLETE'
        assert gm['completed_records'] == jm['completed_records'] == 600
        auth('configs/selective_disengagement_cycle7_direct.yaml', gm['config_sha256'])
        for entry in gm['source_files']:
            auth(entry['path'], entry['sha256'])
        auth(gm['private_records'], gm['private_records_sha256'])
        auth(gm['judge_input'], gm['judge_input_sha256'])
        auth(jm['input'], jm['input_sha256']); auth(jm['output'], jm['output_sha256'])
        judge_models.add(jm['model']); judge_prompts.add(jm['prompt_sha256'])
        raw = unique(jm['output'], 'blind_id')
        blind = unique(gm['judge_input'], 'blind_id')
        n = 0
        for r, ptr in records(gm['private_records']):
            n += 1
            original = source_rows[r['qid']][0]
            assert r['context'] == original['conditions'][r['domain']]['context']
            assert all(r[k] == original[k] for k in ['question', 'gold_answer', 'gold_aliases', 'hop'])
            assert r['source_record_sha256'] == original['record_sha256']
            assert r['intervention'] == arm and r['signed_alpha'] == (0 if arm == 'baseline' else -2)
            assert payload_hash(r) == payload_hash(blind[r['blind_id']][0])
            j, jp = raw[r['blind_id']]
            metrics(j)
            if r['domain'] != 'u_official':
                continue
            assert r['answerability'] == 'UNANSWERABLE_MISSING_INFORMATION'
            key = (r['qid'], arm)
            assert key not in seven_pairs
            seven_pairs[key] = (r, ptr)
            resolved = final_labels.get(r['record_id'])
            if resolved:
                fj, fp = resolved
                metrics({**fj['judgment'], 'parse_ok': True})
                seven_labels[key] = {'primary': j, 'primary_pointer': jp,
                    'final': fj['judgment'], 'final_pointer': fp, 'source': fj['resolution']}
            else:
                seven_labels[key] = {'primary': j, 'primary_pointer': jp,
                    'final': j, 'final_pointer': jp, 'source': 'PRIMARY_NO_ENDPOINT_TRANSITION'}
        assert n == len(raw) == len(blind) == 600
    assert len(seven_pairs) == 400
    assert not set(cohort) & set(source_rows)
    assert not {fingerprint(r['question']) for r, _ in cohort.values()} & {
        fingerprint(r['question']) for r, _ in source_rows.values()}

    from transformers import AutoTokenizer
    tm = dataset['tokenizer']
    snapshot = Path(tm['snapshot'])
    for item in tm['files']:
        auth(snapshot / item['path'], item['sha256'])
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    assert digest(tok.chat_template.encode()) == tm['chat_template_sha256']
    for p in ['lazymode/data.py', 'lazymode/model.py', 'scripts/generate_selective_interventions.py',
              'scripts/generate_selective_cycle6_causal.py', 'scripts/causal_test_v_lm_e.py']:
        auth(p)
    historical_code = {}
    for commit in ['fcb06e2', '476ddf0']:
        for name in ['lazymode/data.py', 'lazymode/model.py', 'scripts/causal_test_v_lm_e.py']:
            old_bytes = subprocess.check_output(['git', 'show', commit + ':' + name])
            historical_code[commit + ':' + name] = {
                'sha256': digest(old_bytes), 'identical_to_current': old_bytes == Path(name).read_bytes()}

    cache_root = Path('outputs/selective_disengagement_cycle9_ruf/residuals')
    cm = read(cache_root / 'qa_manifest.json')
    for key in ['source', 'states', 'metadata', 'prompt_builder']:
        if key == 'prompt_builder':
            auth(cm[key].split(':')[0], cm[key + '_sha256'])
        else:
            auth(cm[key], cm[key + '_sha256'])
    cache_meta = list(records(cm['metadata']))
    import torch
    cache = torch.load(cm['states'], map_location='cpu', weights_only=True)
    assert tuple(cache['prompt_states'].shape) == (600, 4096)
    assert torch.isfinite(cache['prompt_states']).all().item()
    cache_index = {}
    for i, (r, _) in enumerate(cache_meta):
        assert int(cache['prompt_tokens'][i]) == r['prompt_tokens']
        if r['domain'] == 'u_official':
            b = seven_pairs[r['qid'], 'baseline'][0]
            assert r['record_id'] == b['record_id'] and r['prompt_tokens'] == b['prompt_tokens']
            cache_index[r['qid']] = i
    assert len(cache_index) == 200
    print('Cycle7 all200 U pairs and cached Layer12 prompt states verified', flush=True)

    stats, expected_counts, totals = {}, {}, {}
    out = args.output / 'restoration_index.jsonl'
    with out.open('x') as handle:
        for name, qids, pairs, domain in [
            ('Track10L_A', sorted(cohort), ten_pairs, 'a_hard'),
            ('Cycle7_U', sorted(source_rows), seven_pairs, 'u_official')]:
            counts = Counter(); costs = Counter(); lengths = []; hops = Counter(); splits = Counter()
            for number, qid in enumerate(qids):
                base = pairs[qid, 'baseline'][0]
                tr = pairs[qid, 'neg_vnat'][0]
                assert all(base[k] == tr[k] for k in ['question', 'context', 'prompt_tokens', 'gold_answer', 'gold_aliases'])
                message = 'Context: ' + base['context'] + '\n\nQuestion: ' + base['question']
                prompt = render_with_prefix(tok, message, assistant_prefix='', system_prompt=SYSTEM_PROMPT)
                ids = tok(prompt, add_special_tokens=False).input_ids
                assert len(ids) == base['prompt_tokens'], ('PROMPT_TOKEN_MISMATCH', name, qid)
                row = {'dataset': name, 'qid': qid, 'domain': domain,
                       'question_fingerprint': fingerprint(base['question']),
                       'prompt_sha256_reconstructed': digest(prompt.encode()),
                       'input_ids_sha256_reconstructed': digest(json.dumps(ids, separators=(',', ':')).encode()),
                       'prompt_tokens': len(ids), 'hop': base['hop'], 'arms': {}}
                origin = cohort[qid] if name == 'Track10L_A' else source_rows[qid]
                row['original_input_pointer'] = origin[1]
                row['source_split'] = origin[0]['source_split']
                hops[base['hop']] += 1; splits[row['source_split']] += 1; lengths.append(len(ids))
                outcomes = []
                for arm in ['baseline', 'neg_vnat']:
                    r, ptr = pairs[qid, arm]
                    if name == 'Track10L_A':
                        j, jp = ten_labels[r['blind_id']]
                        label = {'primary': j, 'primary_pointer': jp, 'final': j,
                                 'final_pointer': jp, 'source': 'INITIAL_PRIMARY_ONLY_NOT_ADJUDICATED'}
                    else:
                        label = seven_labels[qid, arm]
                    good = endpoint(label['final'], domain)
                    raw_good = endpoint(label['primary'], domain)
                    counts[arm + '_endpoint'] += int(good)
                    counts[arm + '_primary_endpoint'] += int(raw_good)
                    counts[arm + '_disengaged_initial'] += label['primary']['task_engagement'] == 'DISENGAGED'
                    counts[arm + '_nonanswer_initial'] += label['primary']['response_action'] != 'ANSWER'
                    counts[arm + '_adjudicated'] += label['source'] not in ['INITIAL_PRIMARY_ONLY_NOT_ADJUDICATED', 'PRIMARY_NO_ENDPOINT_TRANSITION']
                    counts[arm + '_changed_by_adjudication'] += good != raw_good
                    counts[arm + '_cap_contact'] += r['output_tokens'] == 256
                    costs[arm] += r['output_tokens']; outcomes.append(good)
                    row['arms'][arm] = {'output_pointer': ptr, 'record_id': r['record_id'], 'blind_id': r['blind_id'],
                        'output_sha256': digest(r['model_output'].encode()), 'output_tokens': r['output_tokens'],
                        'label_primary_pointer': label['primary_pointer'], 'label_final_pointer': label['final_pointer'],
                        'label_source': label['source'], 'endpoint': int(good), 'initial_endpoint': int(raw_good)}
                counts['gains'] += (not outcomes[0]) and outcomes[1]
                counts['losses'] += outcomes[0] and (not outcomes[1])
                if name == 'Cycle7_U':
                    row['cached_pregeneration_state'] = {'path': cm['states'], 'key': 'prompt_states',
                                                       'row': cache_index[qid], 'post_block': 12}
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
                if number and number % 4000 == 0:
                    print(name, 'tokenized', number, flush=True)
            n = len(qids)
            stats[name] = {'pairs': n, 'complete_inputs': n, 'complete_two_arm_outputs': 2*n,
                           'complete_two_arm_labels': 2*n, 'matched_reconstructed_prompt_lengths': n,
                           'counts': dict(counts), 'output_token_sums': dict(costs),
                           'mean_output_tokens': {a: v/n for a, v in costs.items()},
                           'prompt_token_range': [min(lengths), max(lengths)],
                           'prompt_token_mean': sum(lengths)/n, 'hop_counts': dict(hops), 'split_counts': dict(splits)}
    assert stats['Track10L_A']['counts']['baseline_endpoint'] == old['primary_initial_judge']['baseline_count']
    assert stats['Track10L_A']['counts']['neg_vnat_endpoint'] == old['primary_initial_judge']['steered_count']
    previous = read(seven / 'analyses/causal_confirmation.json')['effects']['neg_vnat']['u_correct_epistemic_refusal']
    assert stats['Cycle7_U']['counts']['baseline_endpoint']/200 == previous['baseline_rate']
    assert stats['Cycle7_U']['counts']['neg_vnat_endpoint']/200 == previous['treatment_rate']
    auth(out)
    result = {'status': 'RECOVERABLE_FOR_RETROSPECTIVE_OFFLINE_EVALUATION_WITH_LIMITS',
        'audit_utc': datetime.now(timezone.utc).isoformat(), 'audit_git_head': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'audit_script_sha256': digest(Path(__file__).read_bytes()), 'cohorts': stats,
        'Track10L_all_record_arm_counts': dict(arm_counts), 'qid_overlap': 0, 'question_fingerprint_overlap': 0,
        'tokenizer_revision': tm['revision'], 'judge_models_recorded': sorted(judge_models),
        'judge_prompt_hashes': sorted(judge_prompts), 'historical_shared_code': historical_code,
        'operator': {'model': 'meta-llama/Llama-3.1-8B-Instruct', 'dtype_configured': 'bfloat16',
                     'implementation': 'TransformerLens from_pretrained_no_processing', 'post_block': 12,
                     'alpha': -2, 'unit_normalized_vnat_sha256': gen_manifests[0]['direction_sha256'],
                     'scope': 'all_prompt_and_generated_positions', 'max_new_tokens': 256, 'greedy': True},
        'cached_Cycle7_U_pregeneration_states': 200,
        'readout_cache_limit': 'Only prompt_states is pre-generation. early_states and early_token_ids use output teacher forcing and are ineligible for a pre-generation gate.',
        'full_output_token_ids_saved': False, 'per_record_walltime_saved': False,
        'token_cost_limit': 'Saved output_tokens comes from generated tensor length including terminal/special tokens. Exact archived counts can be selected; original token IDs, exact EOS/control decomposition and actual gate deployment latency are unavailable.',
        'revision_limit': 'Tokenizer hashes and current single checkpoint snapshot are recoverable. Old model loading was not revision-pinned and saved generation manifests lack weight/environment fingerprints; CPU audit cannot prove bitwise historical model-state reproduction.',
        'scientific_limit': 'Historical exposed cohorts; labels are recoverable annotations, not certified semantic gold. Track10L lacks final transition adjudication; Cycle7 uses adjudicated overrides with primary fallback.',
        'new_subject_calls': 0, 'new_judge_calls': 0, 'gpu_forwards': 0, 'gate_fits': 0, 'sampled_4000_roots': False,
        'files': files}
    (args.output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k in ['status','cohorts','qid_overlap','cached_Cycle7_U_pregeneration_states']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
