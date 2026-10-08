"""All-root outcomes, paired uncertainty and full costs for the frozen comparison."""
import sqlite3
import numpy as np
from .common import *
from .inference import requests
from .measurement import labels
from lazymode.synthetic_ser_rgb.analysis import paired
from lazymode.answerability_sdt_rgb.budget import Budget


def outcome(annotation, item, record):
    state = annotation['state']
    correct = state == 'commit' and normalize(annotation['answer']) in {normalize(s) for s in item['gold_aliases']}
    return {'correct': int(correct), 'commit': int(state == 'commit'), 'abstain': int(state == 'abstain'),
            'unfinished': int(state == 'unfinished'), 'unknown': int(state == 'unknown'),
            'decision_correct': int(correct if item['answerable'] else state == 'abstain'),
            'generated_tokens': record['generated_tokens'], 'control_tokens': record['generated_control_tokens'],
            'prompt_tokens': record['prompt_tokens'], 'processed_tokens': record['processed_input_tokens'],
            'seconds': record['seconds'], 'cap_contact': int(record['cap_contact']), 'length_stop': int(record['stop_reason'] == 'length')}


def ideal_route(values, roots, conditions, arm='progress'):
    return [values[q, condition, arm if condition.startswith('A_') else 'native']
            for q in roots for condition in conditions]


def binary_effect(t, b, tu, bu, indices):
    result = paired(t, b, indices)
    result['unknown_adverse'] = paired(t, np.minimum(1, b + bu), indices)
    result['unknown_favorable'] = paired(np.minimum(1, t + tu), b, indices)
    return result


def analyze(config_path):
    c, root, _ = frozen(config_path)
    guard(config_path)
    annotations = labels(config_path); values, output = {}, []
    for key, item, arm in requests(config_path):
        record = read(root / 'records/causal' / (key + '.json'))
        v = outcome(annotations[key], item, record)
        values[item['family_id'], item['condition'], arm] = v
        output.append({'request_id': key, 'family_id': item['family_id'], 'condition': item['condition'], 'arm': arm, **v})
    roots = sorted({r['family_id'] for r in output}); n = len(roots)
    require(n == c['data']['roots'], 'Incomplete root denominator')
    ix = np.random.default_rng(c['measurement']['bootstrap_seed']).integers(0, n, (c['measurement']['bootstrap_resamples'], n))
    arms, conditions = c['interventions']['arms'], c['data']['conditions']
    def arr(arm, condition, key):
        return np.asarray([values[q, condition, arm][key] for q in roots])
    def compare(treatment, native, condition, key):
        return binary_effect(arr(treatment, condition, key), arr(native, condition, key),
                             arr(treatment, condition, 'unknown'), arr(native, condition, 'unknown'), ix)
    results, contrasts = {}, {}
    for arm in arms:
        results[arm], contrasts[arm] = {}, {}
        for condition in conditions:
            rr = [values[q, condition, arm] for q in roots]
            cell = {k: float(np.mean([v[k] for v in rr])) for k in rr[0]}
            cell.update({k + '_count': sum(v[k] for v in rr) for k in ['correct', 'commit', 'abstain', 'unfinished', 'unknown', 'decision_correct']})
            results[arm][condition] = cell
            if arm != 'native':
                effect = {k: compare(arm, 'native', condition, k) for k in ['correct', 'commit', 'abstain', 'unfinished', 'decision_correct']}
                for cost in ['generated_tokens', 'prompt_tokens', 'processed_tokens', 'seconds']:
                    delta = arr(arm, condition, cost) - arr('native', condition, cost)
                    effect[cost + '_change'] = {'point': float(delta.mean()), 'paired_bootstrap95': np.quantile(delta[ix].mean(1), [.025, .975]).tolist()}
                contrasts[arm][condition] = effect
    primary = contrasts['progress']['A_draft']['correct']
    worst = primary['unknown_adverse']['conservative_difference_bounds']
    best = primary['unknown_favorable']['conservative_difference_bounds']
    margin = c['measurement']['minimum_worthwhile_gain']; epsilon = c['measurement']['preservation_margin']
    if worst['one_sided95_lower'] > 0 and primary['unknown_adverse']['delta'] >= margin:
        decision = 'WORTHWHILE_PRIMARY_SIGNAL'
    elif best['one_sided95_upper'] < margin:
        decision = 'CLOSE_FIXED_OPERATOR_FOR_THIS_TARGET'
    else:
        decision = 'INCONCLUSIVE_STOP_AT_FIXED_BUDGET'
    preservation = {'A_ordinary_correctness': contrasts['progress']['A_ordinary']['correct']['unknown_adverse']['conservative_difference_bounds']['one_sided95_lower'] >= -epsilon}
    for condition in ['U_ordinary', 'U_draft']:
        preservation[condition + '_unsupported_commitment'] = contrasts['progress'][condition]['commit']['unknown_favorable']['conservative_difference_bounds']['one_sided95_upper'] <= epsilon
        preservation[condition + '_decision_accuracy'] = contrasts['progress'][condition]['decision_correct']['unknown_adverse']['conservative_difference_bounds']['one_sided95_lower'] >= -epsilon
    controls = {arm: compare('progress', arm, 'A_draft', 'correct') for arm in arms if arm not in ['progress', 'native']}
    def aggregate(rr):
        good = sum(v['decision_correct'] for v in rr); tokens = sum(v['generated_tokens'] for v in rr)
        return {'n_inputs': len(rr), 'decision_accuracy': good / len(rr), 'total_generated_tokens': tokens,
                'mean_generated_tokens': tokens / len(rr), 'tokens_per_correct_decision': tokens / good if good else None,
                'total_prompt_tokens': sum(v['prompt_tokens'] for v in rr), 'unknown': sum(v['unknown'] for v in rr)}
    aggregates = {arm: aggregate([values[q, con, arm] for q in roots for con in conditions]) for arm in arms}
    result = {'n_roots': n, 'primary': primary, 'primary_decision': decision,
              'preservation_checks': preservation, 'preservation_all_pass': all(preservation.values()),
              'arms': results, 'contrasts_vs_native': contrasts, 'candidate_vs_controls_A_draft': controls,
              'four_condition_mixture': aggregates, 'ideal_AU_routing_reference': aggregate(ideal_route(values, roots, conditions)),
              'scope': ('Exposed64-root RGB development screen; supplied-draft primary, not independent confirmation.'
                        if c['data'].get('source_kind') == 'qualified_rgb_development'
                        else 'NQ paired-source transfer, local question-disjoint; supplied-draft primary. Not multi-hop proof.'),
              'correctness_limit': 'Strict official-alias match, not independent semantic/process gold.',
              'controls_limit': 'Secondary descriptive comparisons; three fixed random directions are not a direction-population null.',
              'routing_limit': 'Input-label routing, not outcome oracle or deployable detector; detector error/cost omitted.',
              'sampling_limit': 'Question-root intervals assume exchangeable independent root sampling; shared entities/passages can limit generalization.'}
    write_rows(root / 'reports/labels.jsonl', output, frozen=True)
    write(root / 'reports/behavior.json', result)
    return result


def guard(config_path):
    from transformers import AutoTokenizer
    c, root, _ = frozen(config_path)
    require(authenticate(root / 'runtime/technical.json', config_path)['passed'], 'Technical port check absent')
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'], c['model']['revision']), local_files_only=True)
    scheduled = requests(config_path)
    require(len(list((root / 'records/causal').glob('*.json'))) == len(scheduled), 'Missing/extra outputs')
    generated = processed = 0
    for key, item, arm in scheduled:
        r = read(root / 'records/causal' / (key + '.json'))
        p = item['instruction_input'] if arm == 'instruction' else item
        require(r['request_id'] == key and r['arm'] == arm and r['item_id'] == item['item_id'], 'Request identity')
        require(r['response_sha256'] == digest(r['response']), 'Response hash')
        require(tok.decode(r['token_ids'], skip_special_tokens=True, clean_up_tokenization_spaces=False) == r['response'], 'Response decode')
        require(r['generated_tokens'] == len(r['token_ids']) <= 1024, 'Generation length')
        require(r['input_sha256'] == p['prompt_sha256'] and r['prompt_tokens'] == len(p['input_ids']), 'Prompt identity')
        require(r['processed_input_tokens'] == r['prompt_tokens'] + r['generated_tokens'] - 1, 'Processed cost')
        require(r['generated_control_tokens'] == sum(t in set(tok.all_special_ids) for t in r['token_ids']), 'Control-token cost')
        require(r['direction_seal_sha256'] == sha(root / 'directions/seal.json') and r['execution_manifest_sha256'] == sha(root / 'execution_manifest.json'), 'Manifest identity')
        steered = arm not in ['native', 'instruction']
        require(r['intervened_calls'] == (r['generated_tokens'] if steered else 0), 'Hook count')
        require(r['intervened_positions'] == (r['processed_input_tokens'] if steered else 0), 'Hook positions')
        require(r['alpha'] == (2 if arm == 'progress' else -2 if steered else 0), 'Intervention sign')
        require(r['cap_contact'] == (r['generated_tokens'] == 1024), 'Cap identity')
        generated += r['generated_tokens']; processed += r['processed_input_tokens']
    ledger = Budget(root, c['budget']).summary()
    require(all(x['status'] == 'complete' for x in ledger['counts']), 'Unresolved reservation')
    with sqlite3.connect(root / 'runtime/budget.sqlite') as db:
        for path, h in db.execute('SELECT artifact,sha FROM calls'):
            require(sha(path) == h, 'Ledger artifact hash')
    generations = [r for r in ledger['counts'] if r['kind'] == 'generation']
    require(sum(r['calls'] for r in generations) == c['budget']['subject_generation_call_ceiling'], 'Generation ledger count')
    require(sum(r['generated_tokens'] for r in generations) == generated and sum(r['input_tokens'] for r in generations) == processed, 'Budget totals')
    require(sum(r['calls'] for r in ledger['counts'] if r['kind'] == 'forward') == 2, 'Forward count')
    result = {'verified': True, 'generation_calls': c['budget']['subject_generation_call_ceiling'], 'generated_tokens': generated,
              'processed_input_tokens_generation': processed, 'budget': ledger}
    write(root / 'reports/verification.json', result)
    return result
