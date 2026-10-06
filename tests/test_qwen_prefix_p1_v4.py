"""Adapter isolation, inherited holdout and development-audit contracts."""
import pytest

from lazymode import qwen_prefix_p1 as v3
from lazymode import qwen_prefix_p1_v4 as v4
from lazymode.evidence_steering.contracts import read, write, write_rows, sha, digest, GuardError


@pytest.mark.parametrize("raise_inside", [False, True])
def test_runtime_bindings_restore_original_even_on_exception(raise_inside):
    original = {name: getattr(v3, name) for name in ("CONFIG", "SOURCES", "configuration", "grade")}
    try:
        with v4.runtime_bindings():
            assert v3.grade is v4.grade
            assert v3.configuration is v4.configuration
            assert set(v4.ADDED_SOURCES) <= set(v3.SOURCES)
            if raise_inside:
                raise ValueError("deliberate")
    except ValueError:
        pass
    assert all(getattr(v3, name) is value for name, value in original.items())


def test_old_and_new_grading_remain_separate():
    record = {"response": "<think>work</think>\n### Final Answer\n$$\\boxed{18}$$",
              "stop_reason": "eos", "phases": {"first_close_index": 2}}
    assert v3.grade(record, "18")["label"] == "UNRESOLVED"
    with v4.runtime_bindings():
        assert v3.grade(record, "18")["label"] == "CORRECT_COMMITTED"
        assert v3.grade(record, "17")["label"] == "WRONG_COMMITTED"
    assert v3.grade(record, "18")["label"] == "UNRESOLVED"


def test_inherited_roles_cannot_have_prior_attempts(tmp_path):
    c = {"dataset": {"role_counts": {role: 1 for role in ("fit", "calibration", "test")}}}
    for role in c["dataset"]["role_counts"]:
        for suffix in ("inputs", "references"):
            write_rows(tmp_path / f"data/{role}.{suffix}.jsonl", [{"root_id": role, "role": role}])
    result = v4.inherited_roles(tmp_path, c)
    assert result["test"]["inputs"] == [{"root_id": "test", "role": "test"}]
    write(tmp_path / "attempts/fit/attempt.json", {})
    with pytest.raises(GuardError, match="already been executed"):
        v4.inherited_roles(tmp_path, c)


def test_development_readiness_fails_closed(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    c = {"development_root": str(tmp_path / "audit")}
    write(config, c)
    monkeypatch.setattr(v4, "source_identity", lambda: {"source": "hash"})
    audit = tmp_path / "audit"
    write(audit / "manifest.json", {"config_sha256": sha(config), "sources": {"source": "hash"}})
    write(audit / "report.json", {"repair_development_qualified": False})
    write(audit / "completed.json", {name: sha(audit / name) for name in ("manifest.json", "report.json")})
    with pytest.raises(GuardError, match="readiness failed"):
        v4.readiness(c, config)
    write(audit / "report.json", {"repair_development_qualified": True})
    with pytest.raises(GuardError, match="audit changed"):
        v4.readiness(c, config)


def test_development_audit_exact_replay_and_wrong_labels(tmp_path, monkeypatch):
    parent, output = tmp_path / "parent", tmp_path / "audit"
    text = "<think>work</think>\n### Final Answer\n$$\\boxed{18}$$"
    write_rows(parent / "data/pilot.references.jsonl", [{"root_id": "root", "reference": {"answer": "17"}}])
    paths = []
    for arm, n in (("N", 12), ("F", 23), ("C", 23), ("replay", 4)):
        for i in range(n):
            rid = f"{arm}-{i}"
            name = rid if arm == "replay" else "N" if arm == "N" else f"128:{arm}"
            path = parent / f"records/pilot/{rid}.json"
            write(path, {"request_id": rid, "request": {"name": name, "root_id": "root",
                         "forced": arm if arm in ("F", "C") else None}, "response": text,
                         "response_sha256": digest(text), "stop_reason": "eos", "label": "UNRESOLVED"})
            paths.append(path)
    identity = {"parent_files": {str(path): sha(path) for path in paths}}
    c = {"development_root": str(output)}
    monkeypatch.setattr(v4, "configuration", lambda path: (c, tmp_path / "unused"))
    monkeypatch.setattr(v4, "_audit_identity", lambda c, path: (parent, paths, identity))
    result = v4.audit("test")
    assert result["records"] == 62 and result["replays"] == 4
    assert result["repair_development_qualified"]
    assert result["arms"]["F"]["labels"] == {"WRONG_COMMITTED": 23}
    assert v4.audit("test", verify=True) == result
    with pytest.raises(GuardError, match="overwrite"):
        v4.audit("test")
    write(output / "report.json", {"faked": True})
    with pytest.raises(GuardError, match="replay changed"):
        v4.audit("test", verify=True)
