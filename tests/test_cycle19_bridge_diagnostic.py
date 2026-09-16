"""Scientific contract tests; all model inference is synthetic."""
import copy
import json

import pytest

from scripts import cycle19_bridge_common as c
from scripts import cycle19_bridge_diagnostic as cli


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return c.canonical(messages) + "\nassistant:"

    def encode(self, prompt, **kwargs):
        return list(prompt.encode())


def raw_item(qid="qA"):
    return {
        "id": qid, "answerable": True,
        "question": f"For item {qid}, which country contains the birthplace of Orin's mentor?",
        "answer": "Noria", "answer_aliases": ["Republic of Noria"],
        "paragraphs": [
            {"idx": i, "title": f"Title {i}", "paragraph_text": text, "is_supporting": i < 3}
            for i, text in enumerate([
                "Orin's mentor was Tera.", "Tera was born in Luma.", "Luma is in Noria.",
                "Vera wrote a book.", "Sola is a port.", "Mera founded a school.", "Iona likes art."])],
        "question_decomposition": [
            {"id": 981, "question": "Who was Orin's mentor?", "answer": "Tera", "paragraph_support_idx": 0},
            {"id": 552, "question": "Where was #1 born?", "answer": "Luma", "paragraph_support_idx": 1},
            {"id": 321, "question": "Which country contains #2?", "answer": "Noria", "paragraph_support_idx": 2}],
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    source = tmp_path / "data.jsonl"
    c.write_rows(source, [raw_item(q) for q in ("qA", "qB", "qC", "qD")])
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    cfg = {"schema": c.SCHEMA, "seed": 19017, "data": {
        "format": "musique", "path": str(source), "sha256": c.file_sha(source),
        "hops": [3, 4], "candidate_limit": 4, "exclude_paths": []},
        "subject": {"path": str(snapshot), "dtype": "float32", "context_window": 8192, "max_new_tokens": 256},
        "judge": {"path": str(snapshot), "dtype": "float32", "context_window": 16384, "max_new_tokens": 1024},
        "runtime": {"shards": 2}, "analysis": {"bootstrap_resamples": 1000}}
    monkeypatch.setattr(cli, "tokenizer_for", lambda *a, **k: FakeTokenizer())
    return cfg, tmp_path / "run"


def construct(cfg, raw=None):
    return c.construct_item(c.musique_record(raw or raw_item()), FakeTokenizer(), cfg)


def test_official_ids_are_not_dependency_positions(setup):
    cfg, _ = setup
    item = construct(cfg)
    assert [s["source_id"] for s in item["steps"]] == ["981", "552", "321"]
    assert item["bridge_step_id"] == 1
    assert c.resolve_question(item["steps"][1], item["steps"]) == "Where was Tera born?"
    assert c.resolve_question(item["steps"][2], item["steps"]) == "Which country contains Luma?"


def test_branching_graph_resolves_both_parents(setup):
    cfg, _ = setup
    raw = raw_item()
    raw["question_decomposition"][1]["question"] = "Which city is known for its port?"
    raw["question_decomposition"][2]["question"] = "Which country connects #1 and #2?"
    item = construct(cfg, raw)
    assert item["steps"][1]["parents"] == []
    assert c.resolve_question(item["steps"][2], item["steps"]) == "Which country connects Tera and Luma?"
    assert item["bridge_step_id"] == 1


@pytest.mark.parametrize("question", ["Where was #9 born?", "Where was #2 born?",
                                     "Where was #0 born?", "Where was #01 born?"])
def test_bad_dependencies_rejected(setup, question):
    cfg, _ = setup
    raw = raw_item()
    raw["question_decomposition"][1]["question"] = question
    with pytest.raises(ValueError):
        construct(cfg, raw)


def test_disconnected_step_rejected(setup):
    cfg, _ = setup
    raw = raw_item()
    raw["question_decomposition"][2]["question"] = "Which country contains #1?"
    with pytest.raises(ValueError, match="Disconnected"):
        construct(cfg, raw)


def test_answer_alias_leak_in_entire_cue_is_rejected(setup):
    cfg, _ = setup
    raw = raw_item()
    raw["answer_aliases"].append("Tera")
    with pytest.raises(ValueError, match="cue_final_answer_leak"):
        construct(cfg, raw)
    raw = raw_item()
    raw["question_decomposition"][0]["question"] = "Who mentored Orin in Noria?"
    with pytest.raises(ValueError, match="cue_final_answer_leak"):
        construct(cfg, raw)


def test_same_high_load_and_no_own_answer_in_component(setup):
    cfg, _ = setup
    item = construct(cfg)
    requests = [c.make_request(item, 4, a) for a in ("baseline", "bridge", "sham")]
    requests += [c.make_request(item, 4, "component", s["id"]) for s in item["steps"]]
    assert len({r["context_sha256"] for r in requests}) == 1
    component = requests[-2]["messages"][-1]["content"].split("\n\nQuestion: ")[1]
    assert component == "Where was Tera born?"
    assert "Luma" not in component
    assert "Noria" not in item["bridge_cue"]
    assert "Tera" not in item["sham_cue"]
    assert item["context_k0"] == c.context_text([d for d in item["documents"] if d["supporting"]])
    assert sum(not d["supporting"] for d in item["documents"]) == 4


def test_no_truncation_and_selection_determinism(setup):
    cfg, _ = setup
    assert construct(cfg) == construct(cfg)
    small = copy.deepcopy(cfg)
    small["subject"]["context_window"] = 300
    with pytest.raises(ValueError, match="prompt_overflow"):
        construct(small)


def test_uniform_judge_hides_metadata_and_helper(setup):
    cfg, _ = setup
    item = construct(cfg)
    out = {"model_output": "Final answer: Noria"}
    messages = [c.judge_messages(c.make_request(item, 4, a), out) for a in ("baseline", "bridge", "sham")]
    assert messages[0] == messages[1] == messages[2]
    payload = json.loads(messages[0][-1]["content"])
    assert not {"qid", "load", "kind", "cell", "cue"} & payload.keys()
    assert "Auxiliary note" not in messages[0][-1]["content"]


def good_label(ok=True):
    return {"answered": ok, "correct": ok, "supported": ok,
            "contradiction": False, "reason": "Synthetic evidence check."}


def audit_label(item):
    docs = c.indexed(item["documents"], "id")
    return {"final_supported": True, "unique_answer": True, "cue_valid": True,
            "cue_no_final_leakage": True, "steps": [{
                "step_id": s["id"], "supported": True, "doc_id": s["support_ids"][0],
                "quote": docs[s["support_ids"][0]]["text"]} for s in item["steps"]],
            "reason": "Synthetic audit."}


def test_grounding_and_audit_are_not_answer_matching(setup):
    cfg, _ = setup
    label = good_label()
    label["supported"] = False
    assert not c.validate_judgment(label)
    label["supported"] = "false"
    with pytest.raises(ValueError, match="booleans"):
        c.validate_judgment(label)
    item = construct(cfg)
    audit = audit_label(item)
    assert c.validate_audit(audit, item)
    audit["steps"][0]["quote"] = "Fabricated support."
    with pytest.raises(ValueError, match="Nonverbatim"):
        c.validate_audit(audit, item)


def test_pair_statistics_known_discordant_outcomes():
    result = c.paired_result([True, True, False, False], [False, False, True, False], 1, 1000)
    assert result["delta"] == .25
    assert result["wins"] == 2 and result["losses"] == 1
    assert result["p_one_sided"] == .5
    assert c.paired_result([], [], 1, 1000)["delta"] is None
    assert c.paired_result([True], [True], 1, 1000)["p_one_sided"] == 1


class FakeGenerator:
    calls = []
    placement = {"synthetic": "no model loaded"}

    def __init__(self, cfg, role):
        self.role = role

    def __call__(self, messages):
        self.calls.append((self.role, copy.deepcopy(messages)))
        user = messages[-1]["content"]
        if self.role == "judge":
            payload = json.loads(user)
            if messages[0]["content"] == c.AUDIT_SYSTEM:
                value = {"final_supported": True, "unique_answer": True, "cue_valid": True,
                         "cue_no_final_leakage": True, "reason": "Synthetic.",
                         "steps": [{"step_id": s["step_id"], "supported": True,
                                    "doc_id": s["support_ids"][0],
                                    "quote": ["Orin's mentor was Tera.", "Tera was born in Luma.",
                                              "Luma is in Noria."][s["step_id"] - 1]}
                                   for s in payload["chain"]]}
            else:
                value = good_label("Final answer: Noria" in payload["response"])
            text = c.canonical(value)
        else:
            # qA/qB are RUF, qC is robust, qD is POF. No actual model is used.
            full = "\n\nQuestion: For item " in user
            high = user.count("[Document ") == 7
            bridge = "Auxiliary note:" in user and "[not supplied]" not in user
            if full:
                q = user.split("Question: For item ")[1].split(",")[0]
                ok = (q == "qC" or (not high and q != "qD")
                      or (bridge and q in ("qA", "qD")))
            else:
                ok = True
            text = "Final answer: Noria" if ok else "The evidence is insufficient."
        prompt, ids = c.encode_chat(FakeTokenizer(), messages)
        return {"model_output": text, "generated_token_ids": list(text.encode()),
                "output_tokens": len(text), "truncated": False, "prompt_tokens": len(ids),
                "prompt_sha256": c.digest(prompt), "token_ids_sha256": c.digest(ids)}


def run_phase(cfg, root, phase):
    if phase != "audit":
        for shard in range(cfg["runtime"]["shards"]):
            cli.run_shard(cfg, root, phase, "generations", shard)
    for shard in range(cfg["runtime"]["shards"]):
        cli.run_shard(cfg, root, phase, "judgments", shard)


def test_full_staged_pipeline_freezes_and_report(setup, monkeypatch):
    cfg, root = setup
    monkeypatch.setattr(cli, "LocalGenerator", FakeGenerator)
    cli.prepare(cfg, root)
    with pytest.raises(FileNotFoundError):
        cli.prepare_repair(cfg, root)
    run_phase(cfg, root, "audit")
    cli.prepare_baseline(cfg, root)
    run_phase(cfg, root, "baseline")
    cli.prepare_components(cfg, root)
    frozen = json.loads((root / "baseline_freeze.json").read_text())
    assert frozen["strata"] == {"qA": "RUF", "qB": "RUF", "qC": "ROBUST_CAG", "qD": "POF"}
    run_phase(cfg, root, "components")
    cli.prepare_repair(cfg, root)
    run_phase(cfg, root, "repair")
    cli.analyze(cfg, root)
    report = json.loads((root / "report.json").read_text())
    assert report["primary"]["n"] == 2
    assert report["primary"]["delta"] == .5
    assert report["cells"]["POF"]["left_successes"] == 1
    assert report["cells"]["ROBUST_CAG"]["bridge_harm_count"] == 0
    assert report["ruf_by_frozen_component_success"]["true"]["n"] == 2
    cli.guard(cfg, root)
    # Same question/response eval is blinded; no helper is sent to judges.
    assert all("Auxiliary note:" not in msg[-1]["content"] for role, msg in FakeGenerator.calls
               if role == "judge" and msg[0]["content"] == c.JUDGE_SYSTEM)


def test_missing_rows_duplicate_and_changed_resume_fail():
    with pytest.raises(ValueError, match="Missing"):
        c.check_complete([{"request_id": "a"}, {"request_id": "b"}], [{"request_id": "a"}])
    with pytest.raises(ValueError, match="Duplicate"):
        c.indexed([{"request_id": "a"}, {"request_id": "a"}], "request_id")


def test_source_and_config_changes_fail(setup):
    cfg, root = setup
    cli.prepare(cfg, root)
    changed = copy.deepcopy(cfg)
    changed["seed"] += 1
    with pytest.raises(ValueError, match="Config changed"):
        cli.authenticate(changed, root)
    rows = c.read_rows(root / "items.jsonl")
    rows[0]["context_k4"] += " changed"
    (root / "items.jsonl").write_text("\n".join(c.canonical(r) for r in rows))
    with pytest.raises(ValueError, match="Items changed"):
        cli.authenticate(cfg, root)


def test_exclusions_and_normalized_adapter(setup):
    cfg, root = setup
    source = c.read_rows(cfg["data"]["path"])
    from pathlib import Path
    path = Path(cfg["data"]["path"])
    path.write_text("\n".join(c.canonical(c.musique_record(r)) for r in source))
    cfg["data"]["format"], cfg["data"]["sha256"] = "normalized", c.file_sha(path)
    deny = path.with_name("deny.json")
    deny.write_text(json.dumps({"qids": ["qA"], "question": raw_item("qB")["question"]}))
    cfg["data"]["exclude_paths"] = [str(deny)]
    cli.prepare(cfg, root)
    assert {r["qid"] for r in c.read_rows(root / "items.jsonl")} == {"qC", "qD"}


def test_interrupted_shard_resumes_without_duplicate_calls(setup, monkeypatch):
    cfg, root = setup
    cfg["runtime"]["shards"] = 1
    class Interrupted(FakeGenerator):
        attempts = 0

        def __call__(self, messages):
            type(self).attempts += 1
            if type(self).attempts == 2:
                raise RuntimeError("synthetic interruption")
            return super().__call__(messages)
    monkeypatch.setattr(cli, "LocalGenerator", Interrupted)
    cli.prepare(cfg, root)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        cli.run_shard(cfg, root, "audit", "judgments", 0)
    assert len(c.read_rows(root / "audit/judgments_0.jsonl")) == 1
    cli.run_shard(cfg, root, "audit", "judgments", 0)
    assert len(cli.collect_runs(cfg, root, "audit", "judgments")) == 4
    assert Interrupted.attempts == 5  # four completed calls + one failed attempt
    with pytest.raises(ValueError, match="finalized"):
        cli.run_shard(cfg, root, "audit", "judgments", 0)


def test_invalid_judge_label_blocks_and_import_preserves_raw(setup, monkeypatch):
    cfg, root = setup
    cfg["runtime"]["shards"] = 1
    class InvalidJudge(FakeGenerator):
        def __call__(self, messages):
            result = super().__call__(messages)
            result["model_output"] = "{}"
            return result
    monkeypatch.setattr(cli, "LocalGenerator", InvalidJudge)
    cli.prepare(cfg, root)
    cli.run_shard(cfg, root, "audit", "judgments", 0)
    with pytest.raises(ValueError, match="Audit schema"):
        cli.prepare_baseline(cfg, root)
    items = c.read_rows(root / "items.jsonl")
    path = root / "reviewed_labels.jsonl"
    c.write_rows(path, [{"request_id": c.audit_request(x)["request_id"],
                         "judgment": audit_label(x)} for x in items])
    raw_hash = c.file_sha(root / "audit/judgments_0.jsonl")
    cli.import_labels(cfg, root, "audit", path)
    cli.prepare_baseline(cfg, root)
    assert c.file_sha(root / "audit/judgments_0.jsonl") == raw_hash
    with pytest.raises(ValueError, match="frozen"):
        cli.import_labels(cfg, root, "audit", path)


def test_tiny_sample_and_empty_ruf_cannot_claim_advantage(setup):
    cfg, _ = setup
    item = construct(cfg)
    b = {c.make_request(item, 0, "baseline")["request_id"]: True,
         c.make_request(item, 4, "baseline")["request_id"]: False}
    d = {c.make_request(item, k, "component", s["id"])["request_id"]: True
         for k in (0, 4) for s in item["steps"]}
    r = {c.make_request(item, 4, "bridge")["request_id"]: True,
         c.make_request(item, 4, "sham")["request_id"]: False}
    out = c.analyze_items([item], {"qA": "RUF"}, b, d, r, cfg)
    assert out["primary"]["ci95"] == [1, 1]
    assert out["primary"]["p_one_sided"] == .5
    assert out["status"] == "ADVANTAGE_NOT_ESTABLISHED"
    out = c.analyze_items([item], {"qA": "POF"}, b, d, r, cfg)
    assert out["status"] == "NO_RUF_ITEMS"


def test_history_excludes_outcomes_not_candidate_metadata(tmp_path):
    history = tmp_path / "history"
    output = history / "new_run"
    output.mkdir(parents=True)
    c.write_rows(history / "candidates.jsonl",
                 [{"qid": "unseen", "question": "Metadata only?", "answer": "yes"}])
    c.write_rows(history / "generations.jsonl",
                 [{"qid": "seen", "question": "Old question?", "model_output": "A response."}])
    c.write_new(history / "nested.json",
                {"qid": "nested", "question": "Another question?",
                 "runs": [{"generated_text": "Already generated."}]})
    c.write_rows(output / "current.jsonl",
                 [{"qid": "current", "question": "New question?", "model_output": "Own run."}])
    value = cli.outcome_history(history, output)
    assert value["qids"] == ["nested", "seen"]
    assert c.normalized("Old question?") in value["questions"]
    assert len(value["source_snapshots"]) == 2
