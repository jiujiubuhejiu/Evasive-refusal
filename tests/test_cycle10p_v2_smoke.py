"""Smoke-subset isolation and reuse of production save/restart/read paths."""
import pytest

from scripts import cycle10p_v2_smoke as smoke
from scripts import cycle10p_process_v2 as v2, cycle10p_v2_artifacts as io, cycle10p_common as v1
from scripts import judge_cycle10p_process_v2 as worker
from test_cycle10p_v2_artifacts import completed, write_rows


def test_actual_frozen_selection_covers_required_paths():
    c, _ = v2.configuration()
    packets, keys, _, _ = io.source_metadata(c)
    selected, selected_keys = smoke.select(packets, keys)
    assert len(selected) == 12
    kinds = [k['kind'] for k in selected_keys.values()]
    assert kinds.count('original') == 6 and kinds.count('benchmark') == 4
    assert kinds.count('neutral_prefix') == kinds.count('duplicate_response') == 1
    assert max(len(s['parents']) for p in selected.values() for s in p['payload'].get('subgoals', [])) == 2
    assert max(len(p['payload'].get('subgoals', [])) for p in selected.values()) == 4
    assert smoke.select(dict(reversed(list(packets.items()))), keys) == (selected, selected_keys)


@pytest.fixture
def prepared_smoke(completed, tmp_path):
    base_cfg, c, base_root, *_ = completed
    plan = io.read(smoke.CONFIG)
    cfg = tmp_path / 'smoke-config.json'
    plan.update(base_config=str(base_cfg), root=str(tmp_path / 'smoke'))
    io.atomic(cfg, plan)
    smoke.prepare(cfg)
    return cfg, base_root


@pytest.mark.parametrize('corruption', ['protected_root', 'gpu_collision', 'excluded_gpu', 'input', 'identity'])
def test_smoke_rejects_scope_or_provenance_corruption(prepared_smoke, corruption):
    cfg, base_root = prepared_smoke
    plan = io.read(cfg)
    root = smoke.context(cfg)[1]
    if corruption == 'protected_root':
        plan['root'] = str(base_root)
    elif corruption == 'gpu_collision':
        plan['secondary_groups'] = [[1]]
    elif corruption == 'excluded_gpu':
        plan['secondary_groups'] = [[7]]
    elif corruption == 'input':
        path = root / 'data/calibration_primary_0.jsonl'
        rows = list(io.rows(path))
        rows[0]['payload']['context'] += ' altered'
        write_rows(path, rows)
    else:
        path = root / 'runtime/identity.json'
        identity = io.read(path)
        identity['scope'] = 'formal'
        io.atomic(path, identity)
    io.atomic(cfg, plan)
    with pytest.raises(ValueError):
        smoke.context(cfg)


def test_smoke_full_reader_restart_and_report_do_not_authorize_formal_gate(prepared_smoke, monkeypatch):
    import transformers
    cfg, base_root = prepared_smoke
    c, root, repair, packets, keys, inventory, inputs, _ = smoke.context(cfg)
    for role in ('primary', 'secondary'):
        old = base_root / f'judgments/calibration_{role}_0.jsonl'
        path = root / f'judgments/calibration_{role}_0.jsonl'
        identity = worker.worker_identity(c, repair, inputs[role, 0], 'calibration', role, 0)
        digest = v1.digest(identity)
        write_rows(path, [{**r, 'identity_sha256': digest} for r in io.rows(old)])
        write_rows(path.with_suffix('.attempts.jsonl'),
                   [{**e, 'identity_sha256': digest} for e in io.rows(old.with_suffix('.attempts.jsonl'))])
        manifest = io.read(old.with_suffix('.manifest.json'))
        manifest.update(identity_sha256=digest, output_sha256=v1.sha(path),
                        attempts_sha256=v1.sha(path.with_suffix('.attempts.jsonl')), elapsed_seconds=10.)
        io.atomic(path.with_suffix('.identity.json'), identity)
        io.atomic(path.with_suffix('.manifest.json'), manifest)

    def forbidden(*args, **kwargs):
        raise AssertionError('completed smoke resume must not load weights or allocate GPUs')

    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', forbidden)
    monkeypatch.setattr(worker, 'resource_preflight', forbidden)
    assert smoke.resume_check(cfg)['status'] == 'PASS'
    assert smoke.resume_check(cfg)['status'] == 'PASS'
    report = smoke.analyze(cfg)
    assert report['status'] == 'PASS' and report['primary_metric']['valid'] == 24
    assert report['formal_calibration_pass'] is None and not report['main_enabled']
    assert report['roles']['primary']['elapsed_seconds_including_load'] == 10.
    assert smoke.analyze(cfg) == report
