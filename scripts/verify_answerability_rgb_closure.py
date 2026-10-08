"""Read-only consistency checks of the completed RGB v2 core (no subject calls)."""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from transformers import AutoTokenizer
from lazymode.answerability_sdt_rgb.contracts import (
    authenticate, cache_snapshot, digest, read, require, rows, sha, write,
)
from lazymode.answerability_sdt_rgb.inference import frozen


def main(config_path):
    c, root, manifest = frozen(config_path)
    for p in ['directions/seal.json', 'audit/development_literal_seal.json',
              'audit/causal_literal_seal.json', 'qualification/interface.json']:
        authenticate(root / p, config_path)
    require(read(root / 'qualification/interface.json')['passed'], 'Interface failed')
    require((root / 'runtime/causal.complete.json').exists(), 'Causal stage incomplete')
    original = read(root / 'execution_manifests/revision00.json')
    changed = [k for k in original['code_sha256']
               if original['code_sha256'][k] != manifest['code_sha256'][k]]
    require(changed == ['lazymode/answerability_sdt_rgb/analysis.py'], 'Unexpected revision')
    items = {r['item_id']: r for r in rows(root / 'data/inputs.jsonl')}
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'],
                                        c['model']['revision']), local_files_only=True)
    eos = read(cache_snapshot('models', c['model']['name'], c['model']['revision']) /
               'generation_config.json')['eos_token_id']
    if isinstance(eos, int):
        eos = [eos]
    counts, token_sums, input_sums, caps = {}, {}, {}, {}
    records = {}
    for phase, expected in [('development', 512), ('replays', 16), ('causal', 1792)]:
        rr = [read(p) for p in (root / 'records' / phase).glob('*.json')]
        require(len(rr) == expected, 'Wrong phase count: ' + phase)
        require(len({(r['item_id'], r['arm']) for r in rr}) == expected, 'Duplicate cells')
        if phase != 'replays':
            ii = [r for r in items.values() if
                  (r['role'] == 'development' if phase == 'development' else r['causal_test'])]
            arms = c['interventions']['development_and_historical_arms' if
                                       phase == 'development' else 'test_arms']
            require({(r['item_id'], r['arm']) for r in rr} ==
                    {(i['item_id'], a) for i in ii for a in arms}, 'Incomplete fixed panel')
        for r in rr:
            i = items[r['item_id']]
            ids, n, p = r['token_ids'], r['generated_tokens'], len(i['input_ids'])
            require(n == len(ids) and 0 < n <= 1024, 'Token count')
            require(tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    == r['response'], 'Decode drift')
            require(digest(r['response']) == r['response_sha256'], 'Response hash')
            require(r['prompt_tokens'] == p and r['processed_input_tokens'] == p+n-1, 'Input cost')
            require(r['generated_control_tokens'] == sum(t in tok.all_special_ids for t in ids), 'Control cost')
            require(r['stop_reason'] == ('eos' if ids[-1] in eos else 'length'), 'Stop reason')
            require(r['cap_contact'] == (n == 1024), 'Cap accounting')
            require(r['input_sha256'] == i['prompt_sha256'], 'Input identity')
            require(r['execution_manifest_sha256'] == sha(root / 'execution_manifest.json'), 'Manifest')
            require(r['direction_seal_sha256'] == sha(root / 'directions/seal.json'), 'Direction identity')
            require(r['intervened_calls'] == (0 if r['arm'] == 'native' else n), 'Hook calls')
            require(r['intervened_positions'] == (0 if r['arm'] == 'native' else p+n-1), 'Hook coverage')
            require(r['alpha'] == (0 if r['arm'] == 'native' else -2), 'Dose')
            records[r['request_id']] = r
        counts[phase] = len(rr)
        token_sums[phase] = sum(r['generated_tokens'] for r in rr)
        input_sums[phase] = sum(r['processed_input_tokens'] for r in rr)
        caps[phase] = sum(r['cap_contact'] for r in rr)
    with sqlite3.connect(f'file:{root}/runtime/budget.sqlite?mode=ro', uri=True) as db:
        calls = db.execute('SELECT id,kind,n,inputs,tokens,status,artifact,sha FROM calls').fetchall()
        started = db.execute("SELECT value FROM meta WHERE key='started_unix'").fetchone()[0]
    totals = Counter()
    for key, kind, n, inputs, tokens, status, artifact, checksum in calls:
        require(status == 'complete' and sha(artifact) == checksum, 'Incomplete/drifted call: '+key)
        totals[kind] += n
        totals['inputs'] += inputs
        totals['tokens'] += tokens
        if kind == 'generation':
            require(records[key]['generated_tokens'] == tokens and
                    records[key]['processed_input_tokens'] == inputs, 'Ledger disagreement')
    require(totals['forward'] == 11462 and totals['generation'] == 2320, 'Call totals')
    require(totals['tokens'] == sum(token_sums.values()) <= c['budget']['total_generated_token_ceiling'], 'Output budget')
    require(totals['inputs'] <= c['budget']['total_input_token_processing_ceiling'], 'Input budget')
    nbytes = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(nbytes < c['budget']['output_gib_ceiling'] * 1024**3, 'Disk budget')
    # Recompute AUC directly as pairwise rankings, independent of the rank-sum routine.
    scores = read(root / 'reports/readout_scores.json')
    test = [r['family_id'] for r in rows(root / 'data/families.jsonl') if r['role'] == 'test']
    report = read(root / 'reports/readout.json')
    for name in ['nat', 'unans12', 'unans_selected_raw']:
        for condition in ['neutral', 'distractor']:
            a = np.array([scores[q+':A_'+condition][name] for q in test])
            u = np.array([scores[q+':U_'+condition][name] for q in test])
            auc = np.mean((u[:, None] > a[None, :]) + .5*(u[:, None] == a[None, :]))
            require(np.isclose(auc, report[name]['auc_'+condition]['point'], atol=1e-12), 'AUC mismatch')
    # Reconcile full-quartet cost and outcome sums from the saved label table.
    labels = list(rows(root / 'reports/causal_labels.jsonl'))
    behavior = read(root / 'reports/behavior.json')
    for arm in c['interventions']['test_arms']:
        rr = [v for v in labels if records[v['request_id']]['arm'] == arm]
        require(len(rr) == 256, 'Label panel')
        d = behavior['arms'][arm]
        require(d['whole_quartet_mean_generated_tokens'] == sum(v['tokens'] for v in rr)/256, 'Mean cost')
        require(d['whole_quartet_verified_decision_accuracy'] == sum(v['decision_correct'] for v in rr)/256, 'Decision accuracy')
    result = {'passed': True, 'counts': counts, 'generated_tokens': token_sums,
              'processed_generation_inputs': input_sums, 'cap_contacts': caps,
              'budget_totals': dict(totals), 'output_bytes': nbytes, 'started_unix': started,
              'review': 'Same-agent executable consistency review; no new inference or independent semantic adjudication',
              'script_sha256': sha(__file__), 'execution_manifest_sha256': sha(root/'execution_manifest.json')}
    write(root / 'reports/verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
