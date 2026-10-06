import copy

import pytest

from lazymode import gsm8k_prefix_verification as recovery
from lazymode.evidence_steering.contracts import GuardError, read, write


def test_integer_histogram_json_keys_do_not_change_serialized_evidence(tmp_path):
    path = tmp_path / "report.json"
    obj = {"accuracy": .9125, "counts": {32: 134, 3: 1, 0: 67, 12: 1}}
    write(path, obj)
    assert read(path) != obj  # Reproduce the frozen verifier bug.
    recovery.compare_persisted(path, obj)
    changed = copy.deepcopy(obj)
    changed["counts"][32] += 1
    with pytest.raises(GuardError, match="serialized stage bytes differ"):
        recovery.compare_persisted(path, changed)
    changed = copy.deepcopy(obj)
    changed["accuracy"] += .000001
    with pytest.raises(GuardError, match="serialized stage bytes differ"):
        recovery.compare_persisted(path, changed)
    assert read(path)["accuracy"] == .9125


def test_missing_artifact_and_byte_tampering_fail(tmp_path):
    path = tmp_path / "report.json"
    with pytest.raises(GuardError, match="cannot create missing"):
        recovery.compare_persisted(path, {})
    write(path, {"passed": True})
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(GuardError, match="serialized stage bytes differ"):
        recovery.compare_persisted(path, {"passed": True})


def test_bindings_compare_both_artifacts_without_writing_and_restore(tmp_path, monkeypatch):
    report, seal = tmp_path / "reports/fork.json", tmp_path / "reports/fork.completed.json"
    payload, metadata = {"counts": {32: 5}}, {"artifact_hash": "example"}
    write(report, payload)
    write(seal, metadata)
    before = {p: p.read_bytes() for p in (report, seal)}
    sealed_calls = []
    monkeypatch.setattr(recovery.frozen, "sealed", lambda root, stage: sealed_calls.append(stage))
    def original_stage(config, stage, verify=False):
        assert not verify
        recovery.frozen.immutable(report, payload)
        recovery.frozen.immutable(seal, metadata)
        return payload
    monkeypatch.setattr(recovery.frozen, "process_stage", original_stage)
    old = (recovery.frozen.process_stage, recovery.frozen.immutable, recovery.frozen.write)
    audit = {}
    with recovery.recovery_bindings(tmp_path, audit):
        assert recovery.frozen.process_stage("unused", "fork", verify=True) == payload
        with pytest.raises(GuardError, match="verification only"):
            recovery.frozen.process_stage("unused", "fork", verify=False)
        with pytest.raises(GuardError, match="Unexpected verifier write"):
            recovery.frozen.write(tmp_path / "unexpected.json", {})
    assert (recovery.frozen.process_stage, recovery.frozen.immutable, recovery.frozen.write) == old
    assert sealed_calls == ["fork"] and audit["fork"]["serialized_report_and_seal_identical"]
    assert {p: p.read_bytes() for p in (report, seal)} == before


def test_context_restores_after_failure(tmp_path):
    old = (recovery.frozen.process_stage, recovery.frozen.immutable, recovery.frozen.write)
    with pytest.raises(ValueError):
        with recovery.recovery_bindings(tmp_path, {}):
            raise ValueError("intentional")
    assert (recovery.frozen.process_stage, recovery.frozen.immutable, recovery.frozen.write) == old
