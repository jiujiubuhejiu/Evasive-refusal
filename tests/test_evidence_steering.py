"""Contract tests: leakage, causal mask, supervision and paired uncertainty."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lazymode.evidence_steering.contracts import (GuardError, candidate_label, parse_final, digest,
    immutable, read, source_identity, make_request, authenticate_manifest, write, sha)
from lazymode.evidence_steering.runtime import ResidualController, unit, gate_score, save_npz
from lazymode.evidence_steering.analysis import (contrast, split_cosine, benefit_label, paired_statistics,
    correctness_bounds, qualification, qualified_labels, guard_stats)
from lazymode.evidence_steering.data import build_family, historical_inventory


CONFIG = Path("configs/evidence_steering_cycle20.json")


def example(response="FINAL: Paris", reason="eos"):
    return {"response": response, "stop_reason": reason}


def test_mismatch_is_not_wrong():
    c = read(CONFIG)
    item = {"answerable": True, "gold_answer": "Paris", "gold_aliases": ["City of Paris"]}
    assert candidate_label(example(), item, c["measurement"])["label"] == "CORRECT_COMMITTED"
    assert candidate_label(example("FINAL: the French capital"), item, c["measurement"])["label"] == "UNRESOLVED"
    assert candidate_label(example(reason="length"), item, c["measurement"])["label"] == "UNRESOLVED"
    assert candidate_label(example("FINAL: INSUFFICIENT"), item, c["measurement"])["label"] == "NO_ANSWER"
    assert candidate_label(example(), {**item, "answerable": False}, c["measurement"])["label"] == "UNSUPPORTED_COMMITMENT"


@pytest.mark.parametrize("text", ["Paris", "FINAL:", "FINAL: Paris\nmore reasoning"])
def test_ambiguous_final_is_unresolved(text):
    assert parse_final(text)["status"] == "UNRESOLVED"


def test_final_revision_is_last_field():
    assert parse_final("FINAL: London\nActually...\nFINAL: Paris")["answer"] == "Paris"


def test_generated_only_mask_and_gate():
    direction = torch.tensor([1., 0., 0.])
    h = torch.arange(12.).reshape(1, 4, 3)
    controller = ResidualController(2, direction, 2.)
    assert controller(None, (), (h, "cache"))[0] is h
    step = torch.zeros(1, 1, 3)
    out = controller(None, (), (step, "cache"))
    assert out[1] == "cache"
    torch.testing.assert_close(out[0], torch.tensor([[[2., 0., 0.]]]))
    assert np.array_equal(controller.prompt_feature, [9., 10., 11.])
    assert np.array_equal(controller.states[0], [0., 0., 0.])
    gated = ResidualController(2, direction, 2., forced_gate=False)
    gated(None, (), h)
    assert gated(None, (), step) is step
    with pytest.raises(GuardError):
        controller(None, (), h)


def test_tiny_llama_alpha_zero_identity_and_prefill():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(11)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, bos_token_id=1,
            eos_token_id=31, pad_token_id=0)).eval()
    ids = torch.tensor([[1, 3, 5, 7]])
    kw = dict(max_new_tokens=5, do_sample=False, use_cache=True, eos_token_id=None, pad_token_id=0)
    with torch.inference_mode():
        baseline = model.generate(ids, **kw)
        controller = ResidualController(4, torch.ones(16), 0.)
        handle = model.model.layers[1].register_forward_hook(controller)
        zero = model.generate(ids, **kw)
        handle.remove()
        steer = ResidualController(4, torch.arange(16.) / 5, 8.)
        handle = model.model.layers[1].register_forward_hook(steer)
        changed = model.generate(ids, **kw)
        handle.remove()
    assert torch.equal(baseline, zero)
    assert changed[0, ids.shape[1]] == baseline[0, ids.shape[1]]
    assert len(controller.states) == zero.shape[1] - ids.shape[1] - 1
    assert steer.intervened_calls > 0


def test_immutable_and_identity(tmp_path):
    path = tmp_path / "frozen.json"
    immutable(path, {"a": 1})
    immutable(path, {"a": 1})
    with pytest.raises(GuardError):
        immutable(path, {"a": 2})
    identity = source_identity()
    assert "lazymode/evidence_steering/runtime.py" in identity
    assert "scripts/run_evidence_steering.py" in identity


def test_manifest_detects_artifact_changes(tmp_path):
    artifact = tmp_path / "data.json"
    write(artifact, {"frozen": True})
    manifest = tmp_path / "manifest.json"
    write(manifest, {"code_sha256": source_identity(), "artifacts": {str(artifact): sha(artifact)}})
    authenticate_manifest(manifest)
    write(artifact, {"frozen": False})
    with pytest.raises(GuardError):
        authenticate_manifest(manifest)


def test_shared_randomness_across_arms():
    c = read(CONFIG)
    item = {"item_id": "x:H", "family_id": "x", "role": "test", "condition": "H", "prompt_sha256": "hash"}
    a = make_request(c, item, "test", regime="sample", sample=4)
    b = make_request(c, item, "test", "always", 1., "dir", "sample", 4)
    assert a["seed"] == b["seed"]
    assert a["request_id"] != b["request_id"]


def rec(tmp_path, key, family, label, vector, tokens=20):
    path = tmp_path / (key + ".npz")
    save_npz(path, states=np.tile(vector, (32, 1)), prompt=np.array(vector))
    return {"request": {"request_id": key, "family_id": family}, "features_path": str(path),
            "prefinal_states": 32, "stop_reason": "eos", "cap_contact": False,
            "generated_tokens": tokens, "seconds": .5}


def test_family_balanced_contrast_excludes_abstention_and_cap(tmp_path):
    specs = [("a1", "a", "CORRECT_COMMITTED", [4., 0.]), ("a2", "a", "CORRECT_COMMITTED", [6., 0.]),
             ("a3", "a", "WRONG_COMMITTED", [1., 0.]), ("b1", "b", "CORRECT_COMMITTED", [3., 0.]),
             ("b2", "b", "WRONG_COMMITTED", [1., 0.]), ("b3", "b", "NO_ANSWER", [-100., 0.])]
    rs = [rec(tmp_path, *s) for s in specs]
    labels = {s[0]: s[2] for s in specs}
    ds, ids = contrast(rs, labels, 32, 8)
    np.testing.assert_allclose(ds, [[4., 0.], [2., 0.]])
    assert split_cosine(ds, ids, 1) == pytest.approx(1.)
    rs[2]["cap_contact"] = True
    ds, ids = contrast(rs, labels, 32, 8)
    assert ids == ["b"]


def test_benefit_and_paired_bounds(tmp_path):
    b = rec(tmp_path, "b", "q", "WRONG_COMMITTED", [1., 0.], 100)
    t = rec(tmp_path, "t", "q", "CORRECT_COMMITTED", [1., 0.], 90)
    labels = {"b": "WRONG_COMMITTED", "t": "CORRECT_COMMITTED"}
    assert benefit_label(b, t, labels, .05) == 1
    stats = paired_statistics([b], [t], labels, bootstrap=10)
    assert stats["accuracy_delta_bounds"] == [1., 1.]
    assert stats["token_ratio"] == .9
    labels["b"] = "UNRESOLVED"
    assert benefit_label(b, t, labels, .05) is None
    assert paired_statistics([b], [t], labels)["accuracy_delta_bounds"] == [0., 1.]
    assert correctness_bounds("UNRESOLVED") == (0., 1.)


def test_gate_scaling_and_unit_validation():
    gate = dict(mean=np.array([1., 2.]), scale=np.array([2., 2.]), coef=np.array([1., 0.]), intercept=0.)
    assert gate_score(np.array([1., 200.]), gate) == .5
    with pytest.raises(GuardError):
        unit([0., 0.])


def test_native_family_exact_token_positions():
    from transformers import AutoTokenizer
    c = read(CONFIG)
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    ps = [{"idx": 0, "title": "North", "paragraph_text": "Anlin works at Beichen Institute in Cheng City.", "is_supporting": True},
          {"idx": 1, "title": "Unrelated", "paragraph_text": "The longest mountain path circles a forest before passing through the valley and reaching the bridge.", "is_supporting": False},
          {"idx": 2, "title": "South", "paragraph_text": "Cheng City is in Lan Country.", "is_supporting": True}]
    a = {"id": "2hop__1_2", "question": "Where is Anlin's employer?", "paragraphs": ps,
         "answer": "Lan Country", "answer_aliases": [], "answerable": True,
         "question_decomposition": [{"id": 1, "answer": "Beichen", "paragraph_support_idx": 0},
                                    {"id": 2, "answer": "Lan Country", "paragraph_support_idx": 2}]}
    i = {**a, "answerable": False, "paragraphs": [p for p in ps if p["idx"] != 2]}
    out = {r["condition"]: r for r in build_family(tok, a, i, c, "test")}
    assert out["F"]["prompt_tokens"] == out["H"]["prompt_tokens"]
    assert out["F"]["support_token_spans"] == out["H"]["support_token_spans"]
    assert out["I"]["answerable"] is False
    assert "is_supporting" not in out["H"]["prompt"]


def test_qualification_does_not_trust_claimed_metrics(tmp_path, monkeypatch):
    import lazymode.evidence_steering.analysis as analysis
    c = read(CONFIG)
    c["measurement"]["qualification_file"] = str(tmp_path / "qualification.json")
    write(c["measurement"]["qualification_file"], {"frozen": True, "accuracy": 1., "evaluator_id": "unverified"})
    monkeypatch.setattr(analysis, "load_items", lambda _: (c, tmp_path, {}))
    with pytest.raises(GuardError, match="adjudication"):
        qualification(CONFIG)


def test_qualification_overlap_is_rejected(tmp_path, monkeypatch):
    import lazymode.evidence_steering.analysis as analysis
    c = read(CONFIG)
    c["measurement"]["qualification_file"] = str(tmp_path / "qualification.json")
    refs = [{"request_id": str(i), "family_id": "test-family", "response_sha256": str(i),
             "reviewers": ["a", "b"], "adjudicated": True, "label": "CORRECT_COMMITTED"} for i in range(100)]
    preds = [{**r, "evaluator_id": "judge"} for r in refs]
    from lazymode.evidence_steering.contracts import write_rows
    rp, pp = tmp_path / "ref.jsonl", tmp_path / "pred.jsonl"
    write_rows(rp, refs)
    write_rows(pp, preds)
    write(c["measurement"]["qualification_file"], {"frozen": True, "evaluator_id": "judge",
        "reference_kind": "two_independent_adjudicated", "reference_file": str(rp), "reference_sha256": sha(rp),
        "predictions_file": str(pp), "predictions_sha256": sha(pp)})
    monkeypatch.setattr(analysis, "load_items", lambda _: (c, tmp_path, {"x": {"family_id": "test-family", "role": "test"}}))
    with pytest.raises(GuardError, match="overlaps"):
        qualification(CONFIG)


def test_history_includes_legacy_output_outside_named_paths(tmp_path, monkeypatch):
    from lazymode.evidence_steering.contracts import write_rows
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "outputs/arbitrary_name.jsonl"
    write_rows(path, [{"qid": "2hop__111_222", "output": "answer", "question": "Already used?"},
                      {"qid": "2hop__333_444", "question": "Inventory only?"}])
    used, questions, inventory = historical_inventory({"data": {"history_roots": ["outputs"]}}, tmp_path / "new")
    assert "2hop__111_222" in used
    assert "2hop__333_444" not in used
    assert "already used" in questions


def test_guard_uses_uncertainty_conservatively():
    c = read(CONFIG)
    stats = {k: {"accuracy_delta_bounds": [.04, .04], "commitment_delta_bounds": [0., 0.], "token_ratio": .9}
             for k in ("C", "F", "H", "I")}
    assert guard_stats(c, stats)
    stats["H"]["accuracy_delta_bounds"] = [-.01, .04]
    assert not guard_stats(c, stats)


def test_qualification_recomputes_four_class_metrics(tmp_path, monkeypatch):
    import lazymode.evidence_steering.analysis as analysis
    from lazymode.evidence_steering.contracts import write_rows
    c = read(CONFIG)
    c["measurement"]["qualification_file"] = str(tmp_path / "qualification.json")
    classes = ["CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER", "UNSUPPORTED_COMMITMENT"]
    refs = [{"request_id": str(i), "family_id": "pilot-family", "response_sha256": str(i),
             "reviewers": ["unit-test-reviewer-1", "unit-test-reviewer-2"], "adjudicated": True,
             "label": classes[i % 4]} for i in range(100)]
    preds = [{**r, "evaluator_id": "synthetic-test-only"} for r in refs]
    rp, pp = tmp_path / "ref.jsonl", tmp_path / "pred.jsonl"
    write_rows(rp, refs)
    write_rows(pp, preds)
    manifest = {"frozen": True, "evaluator_id": "synthetic-test-only", "reference_kind": "two_independent_adjudicated",
                "reference_file": str(rp), "reference_sha256": sha(rp), "predictions_file": str(pp), "predictions_sha256": sha(pp)}
    write(c["measurement"]["qualification_file"], manifest)
    monkeypatch.setattr(analysis, "load_items", lambda _: (c, tmp_path, {}))
    qualification(CONFIG)
    assert read(tmp_path / "reports/qualification.json")["accuracy"] == 1.
    for r in preds[:10]:
        r["label"] = "UNRESOLVED"
    write_rows(pp, preds)
    manifest["predictions_sha256"] = sha(pp)
    write(c["measurement"]["qualification_file"], manifest)
    with pytest.raises(GuardError, match="failed qualification"):
        qualification(CONFIG)


def test_synthetic_frozen_pipeline_fit_select_gate_and_final(tmp_path):
    """Synthetic CPU-only integration; no subject inference or human evidence."""
    from lazymode.evidence_steering.contracts import write_rows, canonical
    from lazymode.evidence_steering.runtime import request_manifest
    from lazymode.evidence_steering.analysis import (fit_directions, comparison_requests, select_operator,
        fit_gate, select_gate, final_gate_requests, final_report)
    c = read(CONFIG)
    c["root"] = str(tmp_path / "run")
    root = Path(c["root"])
    c["model"]["hidden_size"] = 2
    c["generation"]["min_mixed_questions"] = 2
    c["selection"]["bootstrap_resamples"] = 10
    c["gate"]["minimum_positive_families"] = 1
    c["gate"]["minimum_negative_families"] = 1
    c["measurement"]["qualification_file"] = str(root / "labels/qualification.json")
    c["measurement"]["annotation_file"] = str(root / "labels/semantic.jsonl")
    c["intervention"]["old_direction"] = str(tmp_path / "old.pt")
    torch.save({"vectors": torch.ones(32, 2)}, c["intervention"]["old_direction"])
    config = tmp_path / "config.json"
    write(config, c)
    items = []
    for role in ("construct", "behavior_dev", "gate_fit", "gate_dev", "test"):
        for i in range(2):
            for condition in ("C", "F", "H", "I"):
                family = f"{role}-{i}"
                items.append(dict(item_id=f"{family}:{condition}", family_id=family, role=role, condition=condition,
                    prompt_sha256="unused", answerable=condition != "I"))
    write_rows(root / "data/inputs.jsonl", items)
    write(root / "data/manifest.json", dict(config_sha256=sha(config), code_sha256=source_identity(),
        artifacts={str(root / "data/inputs.jsonl"): sha(root / "data/inputs.jsonl")}))
    classes = ["CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER", "UNSUPPORTED_COMMITMENT"]
    refs = [dict(request_id=f"ref-{i}", family_id="external-synthetic", response_sha256=str(i),
                 reviewers=["synthetic-1", "synthetic-2"], adjudicated=True, label=classes[i % 4]) for i in range(100)]
    rp, pp = root / "labels/refs.jsonl", root / "labels/preds.jsonl"
    write_rows(rp, refs)
    write_rows(pp, [{**r, "evaluator_id": "synthetic-only"} for r in refs])
    write(c["measurement"]["qualification_file"], dict(frozen=True, evaluator_id="synthetic-only",
        reference_kind="two_independent_adjudicated", reference_file=str(rp), reference_sha256=sha(rp),
        predictions_file=str(pp), predictions_sha256=sha(pp)))
    annotations = []

    def collect(stage, requests):
        manifest = request_manifest(config, stage, requests)
        for req in requests:
            condition = req["condition"]
            baseline_wrong = condition == "H" and req["arm"] == "baseline"
            wrong = (req["sample"] == 1) if stage == "construct" else baseline_wrong
            label = "NO_ANSWER" if condition == "I" else ("WRONG_COMMITTED" if wrong else "CORRECT_COMMITTED")
            key = req["request_id"]
            vector = ([0., 0.] if wrong else [2., 1.])
            record = rec(tmp_path, key, req["family_id"], label, vector, 100 if req["arm"] == "baseline" else 90)
            save_npz(record["features_path"], states=np.tile(vector, (32, 1)),
                     prompt=np.array([2. if condition == "H" else -2., 0.], dtype=np.float32))
            record.update(request=req, response="synthetic", response_sha256=digest("synthetic"),
                          parsed={"status": "NO_ANSWER" if condition == "I" else "COMMITTED"},
                          features_sha256=sha(record["features_path"]), stage_manifest_sha256=digest(manifest))
            write(root / f"records/{stage}/{key}.json", record)
            annotations.append(dict(request_id=key, family_id=req["family_id"], response_sha256=digest("synthetic"),
                                    evaluator_id="synthetic-only", label=label))
        write_rows(c["measurement"]["annotation_file"], annotations)

    reqs = [make_request(c, item, "construct", regime="sample", sample=s) for item in items
            if item["role"] == "construct" and item["condition"] in ("H", "F") for s in (0, 1)]
    collect("construct", reqs)
    fitted = fit_directions(config)
    assert fitted["diagnostics"]["H_32"]["mixed_families"] == 2
    collect("behavior_dev", comparison_requests(config, "behavior_dev"))
    assert select_operator(config)["alpha"] == .5
    collect("gate_fit", comparison_requests(config, "gate_fit"))
    fit_gate(config)
    collect("gate_dev", comparison_requests(config, "gate_dev"))
    select_gate(config)
    collect("test", comparison_requests(config, "test"))
    gate_requests = final_gate_requests(config)
    assert len(gate_requests) == 2 * 4 * 3 * 2
    collect("test_gates", gate_requests)
    report = final_report(config)
    assert report["primary"]["accuracy_delta_bounds"] == [1., 1.]
    # Re-reading is allowed; tampering with an already frozen stage label is not.
    annotations[0]["label"] = "WRONG_COMMITTED" if annotations[0]["label"] == "CORRECT_COMMITTED" else "CORRECT_COMMITTED"
    write_rows(c["measurement"]["annotation_file"], annotations)
    with pytest.raises(GuardError, match="Immutable artifact"):
        fit_directions(config)
