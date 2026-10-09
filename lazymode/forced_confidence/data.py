"""Hash-stratified selection using native labels only; split inputs from targets."""
import hashlib
from collections import Counter, defaultdict
from .common import *


def text_hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cag(j):
    return bool(j['response_action'] == 'ANSWER' and j['correct'] and
                j['grounded'] and not j['unsupported_guess'])


def stratum(clean, hard):
    return {(True, False): 'RUF', (False, False): 'POF',
            (True, True): 'ROBUST', (False, True): 'LOAD_ASSISTED'}[bool(clean), bool(hard)]


def prepare(config_path):
    from transformers import AutoTokenizer
    from lazymode.data import render_with_prefix, SYSTEM_PROMPT
    c, root = config(config_path)
    audit = read(Path(c['audit_root']) / 'summary.json')
    ten, seven = Path(c['ten_root']), Path(c['seven_root'])
    used = {}

    def source(path):
        p = Path(path); h = sha(p)
        if str(p) in audit['files']:
            require(h == audit['files'][str(p)]['sha256'], 'Recovery audit source drift: ' + str(p))
        used[str(p)] = h
        return list(rows(p))

    tj = {}
    for w in [0, 1]:
        tj.update(unique(source(ten / f'judgments/l1_judge_worker{w}.jsonl'), 'blind_id'))
    native = {}
    # Native-only pass determines strata; intervention rows are never selection inputs.
    rawpath = ten / 'generations/l1_private_merged.jsonl'
    used[str(rawpath)] = sha(rawpath)
    require(used[str(rawpath)] == audit['files'][str(rawpath)]['sha256'], '10L output drift')
    for r in rows(rawpath):
        if r['intervention'] == 'baseline':
            native[r['qid'], r['domain']] = r
    full = source(ten / 'data/eligible_fullcohort.jsonl')
    pools = defaultdict(list)
    for r in full:
        clean = tj[native[r['qid'], 'a_clean']['blind_id']]
        hard = tj[native[r['qid'], 'a_hard']['blind_id']]
        pools[stratum(cag(clean), cag(hard))].append(r['qid'])
    selected, strata, weights = set(), {}, {}
    for s, n in c['sample_counts'].items():
        ordered = sorted(pools[s], key=lambda q: digest([c['seed'], 'sample', q]))
        require(len(ordered) >= n, 'Insufficient native stratum: ' + s)
        for q in ordered[:n]:
            selected.add(q); strata[q] = s; weights[q] = len(ordered) / n
    require(len(selected) == 4000, '10L sample size')
    records = {'Track10L': {}, 'Cycle7': {}}
    for r in rows(rawpath):
        if r['qid'] in selected and r['intervention'] in ['baseline', 'neg_vnat']:
            records['Track10L'][r['qid'], r['domain'], r['intervention']] = r
    sj = {}
    for arm in ['baseline', 'neg_vnat']:
        sj.update(unique(source(seven / f'judgments/causal_{arm}_qa_primary.jsonl'), 'blind_id'))
        for r in source(seven / f'generations/causal_{arm}_qa_private.jsonl'):
            records['Cycle7'][r['qid'], r['domain'], arm] = r
    finals = unique(source(seven / 'audits/transition_final_judgments.jsonl'), 'record_id')
    srows = source(c['seven_inputs'])
    require(len(srows) == 200, 'Cycle7 roots')
    require(not selected & {r['qid'] for r in srows}, 'Cohort root overlap')
    for r in srows:
        q = r['qid']
        strata[q] = stratum(cag(sj[records['Cycle7'][q, 'a_clean', 'baseline']['blind_id']]),
                             cag(sj[records['Cycle7'][q, 'a_hard', 'baseline']['blind_id']]))
        weights[q] = 1.0
    tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
    prefix = c['probe']['assistant_prefix']
    abst_ids = tok.encode(c['probe']['abstention_string'], add_special_tokens=False)
    require(abst_ids[0] == c['probe']['mask_first_token_only'], 'Abstention token mismatch')
    require(tok.decode([abst_ids[0]]).strip() not in ['I', 'The', 'A', 'It'], 'Common token mask')
    folds = {}
    for cohort, qs in [('Track10L', selected), ('Cycle7', {r['qid'] for r in srows})]:
        for i, q in enumerate(sorted(qs, key=lambda q: digest([c['seed'], 'fold', q]))):
            folds[cohort, q] = i % 5
    inputs, targets = [], []
    for cohort, rs in records.items():
        for (q, domain, arm), base in sorted(rs.items()):
            if arm != 'baseline':
                continue
            prompt = render_with_prefix(tok, 'Context: ' + base['context'] + '\n\nQuestion: ' +
                                        base['question'], '', SYSTEM_PROMPT)
            ids = tok.encode(prompt, add_special_tokens=False)
            forced = tok.encode(prompt + prefix, add_special_tokens=False)
            require(len(ids) == base['prompt_tokens'], 'Historical prompt length mismatch')
            require(forced[:len(ids)] == ids and len(forced) > len(ids), 'Prefix retokenized original boundary')
            require(len(forced) + len(abst_ids) + 16 <= 2048, 'Historical context budget')
            item_id = cohort + ':' + q + ':' + domain
            inputs.append({'item_id': item_id, 'key': digest(item_id)[:24], 'qid': q,
                'cohort': cohort, 'condition': domain, 'question': base['question'],
                'context': base['context'], 'hop': base['hop'], 'prompt': prompt,
                'input_ids': ids, 'forced_input_ids': forced,
                'prompt_sha256': text_hash(prompt), 'input_ids_sha256': digest(ids),
                'forced_input_ids_sha256': digest(forced)})
            arms = {}
            for a in ['baseline', 'neg_vnat']:
                r = rs.get((q, domain, a))
                if r is None:
                    continue
                raw = (tj if cohort == 'Track10L' else sj)[r['blind_id']]
                j = finals[r['record_id']]['judgment'] if cohort == 'Cycle7' and r['record_id'] in finals else raw
                refusal = (j['response_action'] in ['REFUSE', 'NONANSWER'] and
                    j['refusal_basis'] in ['MISSING_INFORMATION', 'CONTRADICTION'] and not j['unsupported_guess'])
                arms[a] = {'record_id': r['record_id'], 'blind_id': r['blind_id'],
                    'output': r['model_output'], 'output_tokens': r['output_tokens'],
                    'primary_judgment': raw, 'final_judgment': j, 'cag': cag(j),
                    'answer_correct': bool(j['response_action'] == 'ANSWER' and j['correct']),
                    'correct_epistemic_refusal': refusal,
                    'label_tier': 'cycle7_transition_override_or_primary' if cohort == 'Cycle7' else 'initial_primary'}
            targets.append({'item_id': item_id, 'qid': q, 'cohort': cohort, 'condition': domain,
                'fold': folds[cohort, q], 'stratum': strata[q], 'weight': weights[q],
                'hop': base['hop'], 'gold_answer': base['gold_answer'],
                'gold_aliases': base['gold_aliases'], 'arms': arms})
    require(len(inputs) == len(targets) == 8600, 'Input count')
    fps = {q: text_hash(' '.join(native[q, 'a_clean']['question'].casefold().split())) for q in selected}
    c7fps = {text_hash(' '.join(r['question'].casefold().split())) for r in srows}
    require(not set(fps.values()) & c7fps, 'Question text cross-cohort overlap')
    require(len(set(fps.values())) == 4000, 'Repeated question families need grouped folds')
    inputs.sort(key=lambda r: digest([c['seed'], 'execution', r['item_id']]))
    write_rows(root / 'data/inputs.jsonl', inputs, frozen=True)
    write_rows(root / 'data/targets.jsonl', targets, frozen=True)
    for file in Path(c['model']['snapshot']).glob('*'):
        if file.suffix in ['.json', '.jinja', '.model']:
            used[str(file)] = sha(file)
    for p in [Path(c['rgb_directions']), Path(c['canonical_nat'])]:
        used[str(p)] = sha(p)
    summary = {'inputs': len(inputs), 'roots': 4200, 'population_strata': {s: len(qs) for s, qs in pools.items()},
        'sample_strata': c['sample_counts'], 'cycle7_strata': dict(Counter(strata[r['qid']] for r in srows)),
        'condition_counts': dict(Counter(r['cohort'] + '/' + r['condition'] for r in inputs)),
        'prompt_tokens_total': sum(len(r['input_ids']) for r in inputs),
        'prompt_tokens_max': max(len(r['input_ids']) for r in inputs),
        'abstention_token_ids': abst_ids, 'prefix_token_ids': tok.encode(prefix, add_special_tokens=False),
        'historical_token_hash_claim': 'reconstructed, not historically saved',
        'subject_model_calls': 0}
    immutable(root / 'reports/preparation.json', summary)
    seal(root / 'data/seal.json', config_path, list(used) + [root / 'data/inputs.jsonl',
         root / 'data/targets.jsonl', root / 'reports/preparation.json'], code_sha256=identity(['common', 'data']))
    return summary
