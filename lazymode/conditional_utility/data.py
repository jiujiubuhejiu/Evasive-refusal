"""Outcome-blind native NQ pair selection, exact padding and frozen provenance."""
from collections import Counter
import json
import re
import shutil
import numpy as np
from .common import *
from lazymode.evidence_steering.data import FILLER, prompt, encode_with_spans
from lazymode.answerability_sdt_rgb.data import alias_present
from lazymode.synthetic_ser_rgb.data import DRAFTS, WRAPPER, INSTRUCTION, append_user, tokenized


def parse_source(r):
    m = re.search(r'Passage:\s*(.*?)\s*Question:\s*(.*?)\s*Answer:\s*$', r['instruction'], re.S)
    require(m is not None, 'source_format')
    return m[1], m[2]


def aliases_for(r):
    raw = r['gt_answer']
    try: values = json.loads(raw)
    except ValueError: values = [raw]
    if not isinstance(values, list): values = [str(values)]
    require(values and all(isinstance(x, str) and normalize(x) for x in values), 'invalid_aliases')
    norms = [normalize(x) for x in values]
    longest = max(norms, key=len)
    require(all(x in longest for x in norms), 'non_nested_or_multiple_components')
    return list(dict.fromkeys(values))


def pad_to(tok, block, target, forbidden):
    """Append neutral text without removing or changing the evidence passage."""
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    size = len(encode(block))
    if size == target: return block
    require(size < target, 'negative_padding')
    filler = [s for s in FILLER if not any(x and x in normalize(s) for x in forbidden)]
    require(filler, 'padding_alias_collision')
    stem = block.rstrip('\n') + '\nNeutral background: '
    needed = target - len(encode(stem + '\n\n'))
    tokens = encode(''.join(filler) * (max(1, needed) // 50 + 2))
    for n in range(max(1, needed - 12), min(len(tokens), needed + 12) + 1):
        text = tok.decode(tokens[:n], clean_up_tokenization_spaces=False).rstrip()
        for ending in ['.\n\n', '\n\n', ' .\n\n', '. \n\n']:
            result = stem + text + ending
            if len(encode(result)) == target: return result
    raise GuardError('cannot_match_document_length')


def family(tok, a, u, c):
    pa, qa = parse_source(a); pu, qu = parse_source(u)
    require(normalize(qa) == normalize(qu), 'pair_identity')
    require(not u['gt_answer'].strip(), 'U_has_answer')
    require(pa != pu, 'identical_evidence')
    require(not re.search(r'\b(current|currently|latest|last|recent|now|how long has|how many years ago)\b', normalize(qa)), 'relative_time_query')
    aliases = aliases_for(a)
    require(alias_present(pa, aliases), 'A_lacks_reference')
    require(not alias_present(pu, aliases), 'U_contains_reference')
    qid = 'nq35_' + digest(normalize(qa))[:20]
    ab, ub = ['Document 1:\n' + pa + '\n\n'], ['Document 1:\n' + pu + '\n\n']
    target = max(len(tok.encode(ab[0], add_special_tokens=False)), len(tok.encode(ub[0], add_special_tokens=False))) + 24
    forbidden = [normalize(x) for x in aliases]
    ab[0] = pad_to(tok, ab[0], target, forbidden); ub[0] = pad_to(tok, ub[0], target, forbidden)
    # The original question string from A is used verbatim for both contexts.
    base = {}
    for label, blocks in [('A', ab), ('U', ub)]:
        text = prompt(tok, qa, blocks); ids, spans = encode_with_spans(tok, text, blocks)
        base[label] = (text, ids, spans)
    require(len(base['A'][1]) == len(base['U'][1]) and base['A'][2] == base['U'][2], 'pair_length_or_position')
    variant = int(digest([c['seed'], qid, 'draft'])[:8], 16) % 4
    result = []
    for condition in c['data']['conditions']:
        label, mode = condition.split('_'); text = base[label][0]
        if mode == 'draft': text = append_user(text, WRAPPER.format(draft=DRAFTS[variant]))
        item = {'item_id': qid + ':' + condition, 'family_id': qid,
                'condition': condition, 'answerable': label == 'A', 'question': qa,
                'gold_aliases': aliases, 'draft': DRAFTS[variant] if mode == 'draft' else None,
                'document_spans': base[label][2], **tokenized(tok, text),
                'instruction_input': tokenized(tok, append_user(text, INSTRUCTION))}
        result.append(item)
    for mode in ['ordinary', 'draft']:
        rr = [r for r in result if r['condition'].endswith(mode)]
        require(rr[0]['prompt_tokens'] == rr[1]['prompt_tokens'], 'variant_length_mismatch')
        require(rr[0]['instruction_input']['prompt_tokens'] == rr[1]['instruction_input']['prompt_tokens'], 'instruction_length_mismatch')
    evidence = {'family_id': qid, 'question': qa, 'gold_aliases': aliases, 'source_A': a,
                'source_U': u, 'A_blocks': ab, 'U_blocks': ub, 'draft_variant': variant,
                'source_labels_inherited': True}
    return result, evidence


def source_pairs(c, root):
    tables = {'answerable': {}, 'unanswerable': {}}; files = []
    for split in ['test', 'val', 'train']:
        for label in tables:
            name = f'nq_{label}_{split}.json'; dest = root / 'sources' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = Path(c['data']['source_cache']) / name
            require(source.exists(), 'Source cache absent')
            if not dest.exists(): shutil.copyfile(source, dest)
            require(sha(source) == sha(dest), 'Source copy mismatch')
            files.append(dest)
            for i, r in enumerate(read(dest)):
                _, question = parse_source(r); key = normalize(question)
                require(key not in tables[label], 'Duplicate question in source class')
                tables[label][key] = {**r, 'source_file': str(dest), 'source_index': i, 'source_split': split,
                                     'source_url': f"https://raw.githubusercontent.com/MaorLavi/unanswerability-directions/{c['data']['dataset_revision']}/data/abstain_aware_prompt/nq/{label}_{split}.json"}
    paired = sorted(tables['answerable'].keys() & tables['unanswerable'].keys())
    require(len(paired) == 705, 'Source pair inventory changed')
    return tables, paired, files


def prepare(config_path):
    from transformers import AutoTokenizer
    c, root = config(config_path)
    if c['data'].get('source_kind') == 'qualified_rgb_development':
        return prepare_rgb(config_path)
    require(not (root / 'data/seal.json').exists(), 'Already frozen')
    h = read(root / 'data/history.json'); questions = set(h['questions'])
    tables, pairs, source_files = source_pairs(c, root)
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'], c['model']['revision']), local_files_only=True)
    ep = root / 'data/input_exclusions.json'
    excluded_review = read(ep) if ep.exists() else {}
    items, evidence, excluded = [], [], []
    for q in sorted(pairs, key=lambda q: digest([c['seed'], 'cycle35', q])):
        if q in questions:
            excluded.append({'question': q, 'reason': 'history'}); continue
        if q in excluded_review:
            excluded.append({'question': q, 'reason': 'input_semantic_review', 'detail': excluded_review[q]}); continue
        try: new, ev = family(tok, tables['answerable'][q], tables['unanswerable'][q], c)
        except GuardError as exc:
            excluded.append({'question': q, 'reason': str(exc)}); continue
        items.extend(new); evidence.append(ev)
        if len(evidence) == c['data']['roots']: break
    write(root / 'reports/inventory.json', {'paired_sources': len(pairs), 'eligible_selected': len(evidence),
          'excluded_counts': dict(Counter(r['reason'] for r in excluded)), 'subject_calls': 0})
    require(len(evidence) == c['data']['roots'], 'Insufficient fresh eligible roots')
    write_rows(root / 'data/inputs.jsonl', items)
    write_rows(root / 'data/evidence.jsonl', evidence)
    write_rows(root / 'data/exclusions.jsonl', excluded)
    sample = sorted(evidence, key=lambda r: digest(['input_audit', c['seed'], r['family_id']]))[:16]
    write_rows(root / 'audit/input_packet.jsonl', sample)
    parent = Path(c['parent_root']); authenticate(parent / 'directions/seal.json')
    (root / 'directions').mkdir(parents=True, exist_ok=True)
    if not (root / 'directions/seal.json').exists():
        shutil.copyfile(parent / 'directions/frozen.npz', root / 'directions/frozen.npz')
        seal(root, 'directions/seal.json', config_path,
             [root / 'directions/frozen.npz', parent / 'directions/frozen.npz', parent / 'directions/seal.json'],
             reused_without_refitting=True)
    files = [root / ('data/' + p) for p in ['inputs.jsonl', 'evidence.jsonl', 'exclusions.jsonl', 'history.json']]
    files += source_files + [root / 'audit/input_packet.jsonl']
    if ep.exists(): files.append(ep)
    write(root / 'data/prepared.json', {'config_sha256': sha(config_path), 'artifacts': {str(p): sha(p) for p in files},
          'roots': [r['family_id'] for r in evidence], 'excluded_counts': dict(Counter(r['reason'] for r in excluded)),
          'source_revision': c['data']['dataset_revision']})
    return verify(config_path)


def verify(config_path):
    from transformers import AutoTokenizer
    c, root = config(config_path)
    if c['data'].get('source_kind') == 'qualified_rgb_development':
        return verify_rgb(config_path)
    path = root / 'data/seal.json'
    m = authenticate(path if path.exists() else root / 'data/prepared.json', config_path)
    authenticate(root / 'directions/seal.json', config_path)
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'], c['model']['revision']), local_files_only=True)
    items = list(rows(root / 'data/inputs.jsonl')); require(len(items) == 1792, 'Incomplete input grid')
    require(len({r['item_id'] for r in items}) == len(items), 'Duplicate item ID')
    for r in items:
        for v in [r, r['instruction_input']]:
            ids = tok.encode(v['prompt'], add_special_tokens=False)
            require(ids == v['input_ids'] and digest(ids) == v['prompt_sha256'], 'Input token identity')
            require(len(ids) == v['prompt_tokens'] <= c['model']['max_prompt_tokens'], 'Input length')
    evidence = list(rows(root / 'data/evidence.jsonl')); h = read(root / 'data/history.json')
    require(len(evidence) == 448 and len({normalize(r['question']) for r in evidence}) == 448, 'Independent roots')
    require(not {normalize(r['question']) for r in evidence} & set(h['questions']), 'Historical question leak')
    by_id = {r['item_id']: r for r in items}
    for ev in evidence:
        reconstructed, _ = family(tok, ev['source_A'], ev['source_U'], c)
        require(all(r == by_id[r['item_id']] for r in reconstructed), 'Prepared quartet drift')
    dirs = np.load(root / 'directions/frozen.npz', allow_pickle=False)
    require(set(dirs.files) == {'progress', 'nat', 'random3101', 'random3102', 'random3103'}, 'Direction inventory')
    for v in dirs.values():
        require(v.shape == (4096,) and np.isfinite(v).all() and abs(float(np.linalg.norm(v)) - 1) < 1e-5, 'Invalid vector')
    limit = sum(7*r['prompt_tokens'] + r['instruction_input']['prompt_tokens'] + 8*1023 for r in items) + 2*7168
    require(limit <= c['budget']['total_input_token_processing_ceiling'], 'Input ceiling')
    result = {'passed': True, 'roots': 448, 'inputs': 1792, 'generation_requests': 14336,
              'input_token_upper': limit, 'excluded_counts': m.get('excluded_counts'),
              'history_overlap_questions': 0, 'paired_document_offsets_and_lengths_equal': True,
              'direction_sha256': sha(root / 'directions/frozen.npz')}
    write(root / 'reports/input_verification.json', result)
    return result


def prepare_rgb(config_path):
    c, root = config(config_path); parent = Path(c['parent_root'])
    require(not (root / 'data/seal.json').exists(), 'Already frozen')
    old = authenticate(parent / 'data/seal.json')
    authenticate(parent / 'directions/seal.json')
    inputs = [r for r in rows(c['data']['source']) if r['role'] == 'screen']
    require(len(inputs) == 256 and {r['family_id'] for r in inputs} == set(old['screen_roots']), 'Changed frozen RGB cohort')
    write_rows(root / 'data/inputs.jsonl', inputs, frozen=True)
    (root / 'directions').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parent / 'directions/frozen.npz', root / 'directions/frozen.npz')
    seal(root, 'directions/seal.json', config_path,
         [root / 'directions/frozen.npz', parent / 'directions/frozen.npz', parent / 'directions/seal.json'], reused_without_refitting=True)
    rgb_parent = Path('outputs/answerability_sdt_rgb_deadline_v2')
    authenticate(rgb_parent / 'data/input_seal.json')
    evidence = [r for r in rows(rgb_parent / 'data/evidence.jsonl') if r['family_id'] in old['screen_roots']]
    write_rows(root / 'data/evidence.jsonl', evidence, frozen=True)
    write_rows(root / 'audit/input_packet.jsonl', [{'family_id': q} for q in old['screen_roots']], frozen=True)
    write(root / 'audit/input_review.json', {'passed': True, 'reviewed_roots': old['screen_roots'],
          'reviewer': 'reuse_frozen_parent_evidence_qualification_and_exact_input_identity',
          'source': str(rgb_parent / 'data/input_seal.json'),
          'limitation': 'Inherited targeted source audit; not64 new independent human evidence reviews.'})
    files = [root / 'data/inputs.jsonl', root / 'data/evidence.jsonl', root / 'audit/input_packet.jsonl',
             parent / 'data/inputs.jsonl', parent / 'data/seal.json', rgb_parent / 'data/input_seal.json']
    write(root / 'data/prepared.json', {'config_sha256': sha(config_path), 'artifacts': {str(p): sha(p) for p in files},
          'roots': old['screen_roots'], 'excluded_counts': {}, 'exposed_development_cohort': True})
    return verify_rgb(config_path)


def verify_rgb(config_path):
    from transformers import AutoTokenizer
    c, root = config(config_path)
    p = root / 'data/seal.json'
    m = authenticate(p if p.exists() else root / 'data/prepared.json', config_path)
    authenticate(root / 'directions/seal.json', config_path)
    original = {r['item_id']: r for r in rows(c['data']['source']) if r['role'] == 'screen'}
    inputs = list(rows(root / 'data/inputs.jsonl'))
    require(len(inputs) == len(original) == 256, 'Changed input grid')
    require(len({r['item_id'] for r in inputs}) == 256, 'Duplicate items')
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'], c['model']['revision']), local_files_only=True)
    for r in inputs:
        require(r == original[r['item_id']], 'Altered parent input')
        for v in [r, r['instruction_input']]:
            ids = tok.encode(v['prompt'], add_special_tokens=False)
            require(ids == v['input_ids'] and digest(ids) == v['prompt_sha256'], 'Input token identity')
            require(len(ids) == v['prompt_tokens'] <= 7168, 'Prompt length')
    require(sha(root / 'directions/frozen.npz') == sha(Path(c['parent_root']) / 'directions/frozen.npz'), 'Changed actuator')
    limit = sum(7*r['prompt_tokens'] + r['instruction_input']['prompt_tokens'] + 8*1023 for r in inputs) + 2*7168
    require(limit <= c['budget']['total_input_token_processing_ceiling'], 'Input ceiling')
    result = {'passed': True, 'roots': 64, 'inputs': 256, 'generation_requests': 2048,
              'all_parent_inputs_exactly_identical': True, 'direction_sha256': sha(root / 'directions/frozen.npz'),
              'input_token_upper': limit, 'exposed_development_cohort': True}
    write(root / 'reports/input_verification.json', result)
    return result
