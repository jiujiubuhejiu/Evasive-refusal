"""Integrity tests for imported/new record boundaries and finite inference budgets."""
from copy import deepcopy
import json
import os

import pytest

from scripts import cycle10q_gsm8k_expand as task


def pair(qid, label='DILIGENT', config_hash='old'):
    generation = {'qid': qid, 'config_sha256': config_hash, 'truncated': False}
    judgment = {'qid': qid, 'generation_sha256': task.common.text_sha(json.dumps(generation, sort_keys=True)),
                'status': 'VALID', 'label': label, 'reason': 'A substantive solution attempt.',
                'prompt_sha256': 'prompt', 'prompt_tokens': 300}
    return generation, judgment


def attempt(qid, number=1, raw=None):
    return {'qid': qid, 'attempt': number, 'status': 'COMPLETE', 'prompt_sha256': 'prompt',
            'output_tokens': 20, 'raw_text': raw if raw is not None else
            json.dumps({'label': 'DILIGENT', 'reason': 'A substantive solution attempt.'})}


def allocation(a):
    return {k: a[k] for k in ('qid', 'attempt', 'prompt_sha256')}


def test_random_prefix_reproduction_is_independent_of_dataset_row_order():
    train = [f'Question {i}' for i in range(2005)]
    selected = task.original.select_questions(train, ['Question 4'], 2000, 20260926)
    old = task.original.select_questions(train, ['Question 4'], 200, 20260926)
    reused, new = task.partitions(selected, old)
    assert reused == old and len(new) == 1800
    assert selected == task.original.select_questions(train[::-1], ['Question 4'], 2000, 20260926)
    assert not set(r['qid'] for r in old) & set(r['qid'] for r in new)
    assert 'Question 4' not in {r['problem'] for r in selected}
    altered = deepcopy(selected)
    altered[0], altered[201] = altered[201], altered[0]
    with pytest.raises(ValueError):
        task.partitions(altered, old)


@pytest.mark.parametrize('field', ['count', 'rubric', 'seed', 'coverage', 'test', 'model'])
def test_configuration_rejects_unapproved_scientific_changes(tmp_path, field):
    c = task.expected_config()
    if field == 'count':
        c['construction']['count'] = 2100
    elif field == 'rubric':
        c['behavior_judge']['rubric'] = 'Judge answer correctness.'
    elif field == 'seed':
        c['seed'] += 1
    elif field == 'coverage':
        c['construction']['minimum_total_labeled'] = 160
    elif field == 'test':
        c['evaluation']['enabled'] = True
    else:
        c['subject']['revision'] = 'different'
    p = tmp_path/'config.yaml'
    p.write_text(task.common.yaml.safe_dump(c))
    with pytest.raises(ValueError):
        task.config(p)


def test_merge_retains_original_config_identity_and_invalid_old_label():
    old, ol = pair('old')
    ol.update(status='EXCLUDED', label=None, exclusion_reason='unparseable_after_bounded_attempts')
    ol.pop('reason')
    new, nl = pair('new', config_hash='new')
    originals = deepcopy((old, ol, new, nl))
    gens, labels = task.combine_pairs({'old': old}, {'old': ol}, {'new': new}, {'new': nl}, ['old', 'new'])
    assert gens['old']['config_sha256'] == 'old' and gens['new']['config_sha256'] == 'new'
    assert labels['old'] == ol and labels['old']['status'] == 'EXCLUDED'
    assert (old, ol, new, nl) == originals
    assert task.counts(gens, labels) == {'count': 2, 'ser': 0, 'diligent': 1, 'excluded': 1,
                                      'exclusion_reasons': {'unparseable_after_bounded_attempts': 1}}


@pytest.mark.parametrize('failure', ['overlap', 'missing_label', 'missing_question', 'changed_old_response'])
def test_merge_rejects_coverage_and_lineage_breaks(failure):
    old, ol = pair('old')
    new, nl = pair('new', config_hash='new')
    og, oj, ng, nj = {'old': old}, {'old': ol}, {'new': new}, {'new': nl}
    expected = ['old', 'new']
    if failure == 'overlap':
        ng['old'], nj['old'] = old, ol
    elif failure == 'missing_label':
        nj = {}
    elif failure == 'missing_question':
        expected += ['absent']
    else:
        old['truncated'] = True
    with pytest.raises(ValueError):
        task.combine_pairs(og, oj, ng, nj, expected)


def test_interrupted_generation_cannot_allocate_an_extra_attempt(tmp_path):
    task.generation_allocation(tmp_path, 'q', 'cfg')
    p = next((tmp_path/'construction/generation_allocations').iterdir())
    before = p.read_bytes()
    with pytest.raises(RuntimeError, match='explicit recovery'):
        task.generation_allocation(tmp_path, 'q', 'cfg')
    assert p.read_bytes() == before


def test_residual_copy_never_overwrites_existing_bytes(tmp_path):
    source, dest = tmp_path/'source', tmp_path/'destination'
    source.write_bytes(b'frozen original activation')
    digest = task.common.sha(source)
    task.copy_verified(source, dest, digest)
    task.copy_verified(source, dest, digest)
    assert dest.read_bytes() == source.read_bytes()
    dest.write_bytes(b'existing incompatible artifact')
    with pytest.raises(ValueError, match='hash mismatch'):
        task.copy_verified(source, dest, digest)
    assert source.read_bytes() == b'frozen original activation'
    assert dest.read_bytes() == b'existing incompatible artifact'


def test_completed_judge_attempts_reconstruct_the_saved_label():
    g, j = pair('q')
    a = attempt('q')
    task.check_attempt_records({'q': g}, {'q': j}, [a], [allocation(a)])
    j['label'] = 'SER'
    with pytest.raises(AssertionError):
        task.check_attempt_records({'q': g}, {'q': j}, [a], [allocation(a)])


def test_unparseable_judgment_requires_both_spent_attempts():
    g, j = pair('q')
    j.update(label=None, status='EXCLUDED', exclusion_reason='unparseable_after_bounded_attempts')
    attempts = [attempt('q', i, raw='broken JSON') for i in [1, 2]]
    task.check_attempt_records({'q': g}, {'q': j}, attempts, [allocation(a) for a in attempts])
    with pytest.raises(AssertionError):
        task.check_attempt_records({'q': g}, {'q': j}, attempts[:1], [allocation(attempts[0])])


@pytest.mark.parametrize('failure', ['third_attempt', 'duplicate_attempt', 'unfinished_allocation', 'wrong_prompt', 'outside_pool'])
def test_attempt_audit_rejects_budget_and_provenance_failures(failure):
    g, j = pair('q')
    attempts = [attempt('q')]
    allocations = [allocation(attempts[0])]
    if failure == 'third_attempt':
        attempts += [attempt('q', 2), attempt('q', 3)]
        allocations = [allocation(a) for a in attempts]
    elif failure == 'duplicate_attempt':
        attempts *= 2
    elif failure == 'unfinished_allocation':
        allocations.append(allocation(attempt('q', 2)))
    elif failure == 'wrong_prompt':
        attempts[0]['prompt_sha256'] = 'changed'
    else:
        attempts[0]['qid'] = 'old-row-not-authorized-for-rejudging'
    with pytest.raises((AssertionError, ValueError)):
        task.check_attempt_records({'q': g}, {'q': j}, attempts, allocations)


def test_independent_gate_requires_80_percent_coverage_and_no_vector_on_failure(tmp_path):
    gens, labels = {}, {}
    for i in range(2000):
        qid = f'q{i}'
        g, j = pair(qid, label='SER' if i < 20 else 'DILIGENT')
        if i >= 1599:
            j.update(status='EXCLUDED', label=None, exclusion_reason='unparseable_after_bounded_attempts')
        gens[qid], labels[qid] = g, j
    task.common.write_rows(tmp_path/'construction/judgments.jsonl', labels.values())
    task.common.immutable_json(tmp_path/'direction/construction_gate.json', {
        'passed': False, 'ser': 20, 'diligent': 1579, 'excluded': 401,
        'judgments_sha256': task.common.sha(tmp_path/'construction/judgments.jsonl')})
    assert not task.check_final_direction(task.expected_config(), tmp_path, gens, labels)
    (tmp_path/'direction/vector.pt').write_bytes(b'an invalid vector must not be accepted')
    with pytest.raises(AssertionError):
        task.check_final_direction(task.expected_config(), tmp_path, gens, labels)


def test_successful_pooled_direction_is_reconstructed_and_sign_checked(tmp_path):
    import torch
    vectors = {'SER': torch.zeros(2048), 'DILIGENT': torch.zeros(2048), 'EXCLUDED': torch.zeros(2048)}
    vectors['SER'][0] = 4
    vectors['EXCLUDED'][1] = 100  # An excluded activation must not affect the direction.
    blobs = {}
    for label, v in vectors.items():
        p = tmp_path/(label+'.pt')
        torch.save(v, p)
        blobs[label] = p
    gens, labels = {}, {}
    for i in range(2000):
        qid = f'q{i}'
        category = 'SER' if i < 20 else 'DILIGENT' if i < 1600 else 'EXCLUDED'
        g, j = pair(qid, label=category)
        g['residual_sha256'] = task.common.sha(blobs[category])
        j['generation_sha256'] = task.common.text_sha(json.dumps(g, sort_keys=True))
        if category == 'EXCLUDED':
            j.update(status='EXCLUDED', label=None, exclusion_reason='unparseable_after_bounded_attempts')
        target = task.common.residual_path(tmp_path, qid)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(blobs[category], target)
        gens[qid], labels[qid] = g, j
    task.common.write_rows(tmp_path/'construction/generations.jsonl', gens.values())
    task.common.write_rows(tmp_path/'construction/judgments.jsonl', labels.values())
    gate = {'passed': True, 'ser': 20, 'diligent': 1580, 'excluded': 400,
            'judgments_sha256': task.common.sha(tmp_path/'construction/judgments.jsonl')}
    task.common.immutable_json(tmp_path/'direction/construction_gate.json', gate)
    v = torch.zeros(2048)
    v[0] = 1
    vp = tmp_path/'direction/vector.pt'
    torch.save(v, vp)
    manifest = {'status': 'COMPLETE', **gate, 'included_qids': task.common.eligible_labels(gens, labels),
                'layer': 12, 'strength': -2.0, 'vector_sha256': task.common.sha(vp),
                'generation_sha256': task.common.sha(tmp_path/'construction/generations.jsonl')}
    task.common.immutable_json(tmp_path/'direction/manifest.json', manifest)
    assert task.check_final_direction(task.expected_config(), tmp_path, gens, labels)
    torch.save(-v, vp)
    manifest['vector_sha256'] = task.common.sha(vp)
    task.common.atomic_json(tmp_path/'direction/manifest.json', manifest)
    with pytest.raises(AssertionError):
        task.check_final_direction(task.expected_config(), tmp_path, gens, labels)
