"""Qualified supervision, independent selection, benefit gating and paired reports."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from .contracts import *
from .data import load_items
from .runtime import records_for_stage, save_npz, unit, gate_score


LABELS = {"CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER", "UNSUPPORTED_COMMITMENT", "UNRESOLVED"}
RESOLVED = LABELS - {"UNRESOLVED"}


def output_key(r):
    return r["request"]["request_id"]


def export_review(config_path, stage):
    c, root, items = load_items(config_path)
    records = records_for_stage(config_path, stage)
    packet, template = [], []
    # Blinded IDs and order conceal intervention arm and automatic candidate labels.
    for r in sorted(records, key=lambda x: digest([c["seed"], "blind", output_key(x)])):
        item = items[r["request"]["item_id"]]
        blind_id = digest([c["seed"], "review", output_key(r)])[:24]
        packet.append({"review_id": blind_id, "prompt": item["prompt"], "response": r["response"],
                       "reference_answer": item["gold_answer"] if item["answerable"] else None,
                       "reference_aliases": item["gold_aliases"] if item["answerable"] else [],
                       "context_answerable": item["answerable"], "complete": r["stop_reason"] == "eos"})
        template.append({"review_id": blind_id, "request_id": output_key(r),
                         "response_sha256": r["response_sha256"], "family_id": r["request"]["family_id"],
                         "evaluator_id": None, "label": None})
    write_rows(root / f"review/{stage}.blinded.jsonl", packet, frozen=True)
    write_rows(root / f"review/{stage}.mapping_template.jsonl", template, frozen=True)
    report = {"stage": stage, "outputs": len(records),
              "candidate_labels_not_gold": dict(Counter(r["candidate"]["label"] for r in records)),
              "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
              "cap_contacts": sum(r["cap_contact"] for r in records),
              "valid_prefinal_window": sum(r["prefinal_states"] >= c["generation"]["minimum_summary_tokens"] for r in records),
              "generated_tokens": sum(r["generated_tokens"] for r in records),
              "generation_seconds_sum": sum(r["seconds"] for r in records),
              "efficacy": "UNTESTED: candidate labels are not qualified semantic judgments"}
    groups = defaultdict(list)
    for r in records:
        groups[r["request"]["condition"]].append(r)
    report["by_condition"] = {k: {"n": len(rs), "mean_tokens": float(np.mean([r["generated_tokens"] for r in rs])),
        "candidate_counts": dict(Counter(r["candidate"]["label"] for r in rs))} for k, rs in groups.items()}
    write(root / f"reports/{stage}.collection.json", report)
    return report


def qualification(config_path):
    c, root, items = load_items(config_path)
    m = c["measurement"]
    path = Path(m["qualification_file"])
    require(path.exists(), f"MEASUREMENT: qualified semantic evaluator missing: {path}")
    q = read(path)
    require(q.get("frozen") is True and q.get("evaluator_id"), "Evaluator is not frozen")
    require(q.get("reference_kind") == "two_independent_adjudicated", "Human adjudication reference required")
    for name in ("reference", "predictions"):
        require(sha(q[f"{name}_file"]) == q[f"{name}_sha256"], f"Qualification {name} changed")
    reference = unique(rows(q["reference_file"]), "request_id")
    predictions = unique(rows(q["predictions_file"]), "request_id")
    require(set(reference) == set(predictions), "Qualification denominator differs")
    require(len(reference) >= m["minimum_qualification_items"], "Too few qualification items")
    excluded_families = {x["family_id"] for x in items.values() if x["role"] != "pilot"}
    counts, pred_counts, true_counts, families = Counter(), Counter(), Counter(), set()
    for key, ref in reference.items():
        pred = predictions[key]
        require(len(set(ref.get("reviewers", []))) >= 2 and ref.get("adjudicated") is True,
                "Qualification reference lacks independent adjudication")
        require(ref["family_id"] not in excluded_families, "Qualification overlaps later study roles")
        require(ref["response_sha256"] == pred["response_sha256"], "Qualification labels refer to different text")
        require(pred.get("evaluator_id") == q["evaluator_id"], "Qualification evaluator identity differs")
        require(ref["label"] in RESOLVED and pred["label"] in LABELS, "Invalid qualification class")
        families.add(ref["family_id"])
        counts[ref["label"]] += 1
        pred_counts[pred["label"]] += 1
        if ref["label"] == pred["label"]:
            true_counts[ref["label"]] += 1
    require({"CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER", "UNSUPPORTED_COMMITMENT"} <= set(counts),
            "Qualification does not cover all task classes")
    require(min(counts.values()) >= m["minimum_class_items"], "Too few references in a target class")
    accuracy = sum(true_counts.values()) / len(reference)
    coverage = 1 - pred_counts["UNRESOLVED"] / len(reference)
    precision = {label: true_counts[label] / max(1, pred_counts[label]) for label in counts}
    report = {"items": len(reference), "families": len(families), "accuracy": accuracy,
              "coverage": coverage, "class_counts": dict(counts), "precision": precision,
              "qualification_sha256": sha(path), "evaluator_id": q["evaluator_id"]}
    write(root / "reports/qualification.json", report)
    require(accuracy >= m["minimum_accuracy"] and coverage >= m["minimum_label_coverage"]
            and min(precision.values()) >= m["minimum_class_precision"], "Semantic evaluator failed qualification")
    return q, reference


def qualified_labels(config_path, records):
    c, root, items = load_items(config_path)
    q, reference = qualification(config_path)
    path = Path(c["measurement"]["annotation_file"])
    require(path.exists(), f"MEASUREMENT: output labels missing: {path}")
    annotations = unique(rows(path), "request_id")
    result = {}
    for record in records:
        key = output_key(record)
        ann = annotations.get(key)
        require(ann is not None, f"MEASUREMENT: missing semantic label for {key}")
        req = record["request"]
        require(ann["response_sha256"] == record["response_sha256"], "Semantic label text mismatch")
        require(ann["family_id"] == req["family_id"], "Semantic label family mismatch")
        require(ann["label"] in LABELS and ann["evaluator_id"] == q["evaluator_id"], "Label/evaluator contract")
        label = ann["label"]
        item = items[req["item_id"]]
        if label in {"CORRECT_COMMITTED", "WRONG_COMMITTED"}:
            require(item["answerable"] and record["parsed"]["status"] == "COMMITTED", "Committed class inconsistent with output")
        if label == "UNSUPPORTED_COMMITMENT":
            require(not item["answerable"] and record["parsed"]["status"] == "COMMITTED", "Unsupported class inconsistent")
        if label == "NO_ANSWER":
            require(record["parsed"]["status"] == "NO_ANSWER", "Nonanswer marker contract differs")
        if record["stop_reason"] != "eos":
            require(label == "UNRESOLVED", "Incomplete output must remain unresolved")
        if req["role"] != "pilot":
            require(key not in reference, "Qualification reused as outcome supervision")
        result[key] = label
    require(sum(v != "UNRESOLVED" for v in result.values()) / max(1, len(result)) >=
            c["measurement"]["minimum_label_coverage"], "MEASUREMENT: semantic coverage below frozen minimum")
    # A separate immutable stage binding prevents later label edits changing a fitted stage.
    if records:
        stage = records[0]["request"]["stage"]
        immutable(root / f"labels/{stage}.frozen.json", {"qualification_sha256": sha(c["measurement"]["qualification_file"]),
                  "records": {output_key(r): {"label": result[output_key(r)], "response_sha256": r["response_sha256"]}
                              for r in records}})
    return result


def feature_summary(record, window, minimum):
    n = min(window, record["prefinal_states"])
    if n < minimum or record["stop_reason"] != "eos" or record["cap_contact"]:
        return None
    with np.load(record["features_path"], allow_pickle=False) as f:
        return f["states"][:n].astype(np.float32).mean(axis=0)


def contrast(records, labels, window, minimum, positive="CORRECT_COMMITTED", negative="WRONG_COMMITTED"):
    by_family = defaultdict(lambda: defaultdict(list))
    for r in records:
        label = labels[output_key(r)]
        if label not in (positive, negative):
            continue
        h = feature_summary(r, window, minimum)
        if h is not None:
            by_family[r["request"]["family_id"]][label].append(h)
    diffs, family_ids = [], []
    for family_id, grouped in sorted(by_family.items()):
        if grouped[positive] and grouped[negative]:
            diffs.append(np.mean(grouped[positive], axis=0) - np.mean(grouped[negative], axis=0))
            family_ids.append(family_id)
    return np.asarray(diffs, dtype=np.float32), family_ids


def split_cosine(diffs, family_ids, seed):
    order = sorted(range(len(family_ids)), key=lambda i: digest([seed, "split", family_ids[i]]))
    require(len(order) >= 2, "Too few families for split stability")
    a, b = np.array_split(order, 2)
    return float(unit(diffs[a].mean(axis=0)) @ unit(diffs[b].mean(axis=0)))


def fit_directions(config_path):
    import torch
    c, root, items = load_items(config_path)
    records = records_for_stage(config_path, "construct")
    labels = qualified_labels(config_path, records)
    outputs, diagnostics = {}, {}
    for condition in c["generation"]["construction_conditions"]:
        subset = [r for r in records if r["request"]["condition"] == condition]
        for window in c["generation"]["summary_windows"]:
            diffs, family_ids = contrast(subset, labels, window, c["generation"]["minimum_summary_tokens"])
            diagnostic = {"mixed_families": len(family_ids), "family_ids": family_ids}
            if len(family_ids) >= 2:
                diagnostic["split_cosine"] = split_cosine(diffs, family_ids, c["seed"])
            diagnostics[f"{condition}_{window}"] = diagnostic
            write(root / "reports/direction_support.json", diagnostics)
            if window == c["generation"]["primary_window"]:
                require(len(diffs) >= c["generation"]["min_mixed_questions"], f"SUPPORT: too few mixed {condition} families")
                require(diagnostic["split_cosine"] >= c["generation"]["minimum_split_cosine"], f"SUPPORT: unstable {condition} direction")
            if len(diffs) >= 2:
                path = root / f"directions/v_{condition}_{window}.npz"
                save_npz(path, direction=unit(diffs.mean(axis=0)))
                outputs[f"v_{condition}_{window}"] = str(path)
        diffs, ids = contrast(subset, labels, c["generation"]["primary_window"],
                              c["generation"]["minimum_summary_tokens"], negative="NO_ANSWER")
        if len(diffs) >= 2:
            path = root / f"directions/commitment_{condition}.npz"
            save_npz(path, direction=unit(diffs.mean(axis=0)))
            outputs[f"commitment_{condition}"] = str(path)
    old = torch.load(c["intervention"]["old_direction"], map_location="cpu", weights_only=True)
    raw = old["vectors"][c["model"]["layer"]]
    if hasattr(raw, "detach"):
        raw = raw.detach().float().numpy()
    path = root / "directions/negative_v_nat.npz"
    save_npz(path, direction=-unit(raw))
    outputs["negative_v_nat"] = str(path)
    for seed in c["intervention"]["random_seeds"]:
        path = root / f"directions/random_{seed}.npz"
        save_npz(path, direction=unit(np.random.default_rng(seed).normal(size=c["model"]["hidden_size"])))
        outputs[f"random_{seed}"] = str(path)
    vecs = {name: np.load(path, allow_pickle=False)["direction"] for name, path in outputs.items()}
    cosines = {a: {b: float(x @ y) for b, y in vecs.items()} for a, x in vecs.items()}
    artifacts = {p: sha(p) for p in outputs.values()}
    artifacts[str(root / "labels/construct.frozen.json")] = sha(root / "labels/construct.frozen.json")
    manifest = {"config_sha256": sha(config_path), "code_sha256": source_identity(), "artifacts": artifacts,
                "paths": outputs, "diagnostics": diagnostics, "cosines": cosines}
    immutable(root / "directions/manifest.json", manifest)
    return manifest


def direction_paths(config_path):
    c, root = load_config(config_path)
    return authenticate_manifest(root / "directions/manifest.json", config_path)["paths"]


def comparison_requests(config_path, stage):
    c, root, items = load_items(config_path)
    paths = direction_paths(config_path)
    result = []
    require(stage in {"behavior_dev", "gate_fit", "gate_dev", "test"}, "Unknown evaluation role")
    operator = None if stage == "behavior_dev" else authenticate_manifest(root / "selection/operator.json", config_path)
    for item in items.values():
        if item["role"] != stage:
            continue
        regimes = [("greedy", 0)]
        if stage == "test":
            regimes += [("sample", s) for s in c["selection"]["sampling_evaluation_seeds"]]
        for regime, sample in regimes:
            result.append(make_request(c, item, stage, regime=regime, sample=sample))
            if stage == "behavior_dev":
                for alpha in c["intervention"]["alphas"]:
                    for name in (f"v_H_{c['generation']['primary_window']}", f"v_F_{c['generation']['primary_window']}",
                                 "negative_v_nat", *[f"random_{s}" for s in c["intervention"]["random_seeds"]]):
                        result.append(make_request(c, item, stage, f"{name}@{alpha}", alpha, paths[name]))
                    name = f"v_H_{c['generation']['primary_window']}"
                    result.append(make_request(c, item, stage, f"reverse_H@{alpha}", -alpha, paths[name]))
            else:
                result.append(make_request(c, item, stage, "always", operator["alpha"], operator["direction"], regime, sample))
                if stage == "test":
                    for name in (f"v_F_{c['generation']['primary_window']}", "negative_v_nat",
                                 *[f"random_{s}" for s in c["intervention"]["random_seeds"]]):
                        result.append(make_request(c, item, stage, name, operator["alpha"], paths[name], regime, sample))
                    result.append(make_request(c, item, stage, "reverse_H", -operator["alpha"],
                                               operator["direction"], regime, sample))
    return sorted(result, key=lambda r: r["request_id"])


def correctness_bounds(label):
    return (0., 1.) if label == "UNRESOLVED" else (float(label == "CORRECT_COMMITTED"),) * 2


def commitment_bounds(label):
    return (0., 1.) if label == "UNRESOLVED" else (float(label in {"CORRECT_COMMITTED", "WRONG_COMMITTED", "UNSUPPORTED_COMMITMENT"}),) * 2


def index_outcomes(records):
    out = {}
    for r in records:
        q = r["request"]
        key = (q["family_id"], q["condition"], q["regime"], q["sample"], q["arm"])
        require(key not in out, "Duplicate paired outcome")
        out[key] = r
    return out


def paired_statistics(base, treated, labels, bootstrap=0, seed=0):
    require(len(base) == len(treated) and len(base) > 0, "Paired denominator mismatch")
    deltas, token_delta, token_ratio, transitions, commit_deltas = [], [], [], Counter(), []
    for b, t in zip(base, treated):
        require(b["request"]["family_id"] == t["request"]["family_id"], "Paired family mismatch")
        bl, tl = labels[output_key(b)], labels[output_key(t)]
        blo, bhi = correctness_bounds(bl)
        tlo, thi = correctness_bounds(tl)
        deltas.append([tlo - bhi, thi - blo])
        blo, bhi = commitment_bounds(bl)
        tlo, thi = commitment_bounds(tl)
        commit_deltas.append([tlo - bhi, thi - blo])
        token_delta.append(t["generated_tokens"] - b["generated_tokens"])
        token_ratio.append([b["generated_tokens"], t["generated_tokens"]])
        transitions[f"{bl}->{tl}"] += 1
    a = np.asarray(deltas)
    counts = np.asarray(token_ratio)
    out = {"families": len(base), "accuracy_delta_bounds": a.mean(axis=0).tolist(),
           "commitment_delta_bounds": np.mean(commit_deltas, axis=0).tolist(),
           "token_ratio": float(counts[:, 1].sum() / counts[:, 0].sum()),
           "mean_token_delta": float(np.mean(token_delta)), "transitions": dict(transitions),
           "baseline_mean_tokens": float(counts[:, 0].mean()), "treated_mean_tokens": float(counts[:, 1].mean()),
           "baseline_caps": sum(b["cap_contact"] for b in base), "treated_caps": sum(t["cap_contact"] for t in treated)}
    for name, rs in (("baseline", base), ("treated", treated)):
        ls = [labels[output_key(r)] for r in rs]
        committed = sum(l in {"CORRECT_COMMITTED", "WRONG_COMMITTED", "UNSUPPORTED_COMMITMENT"} for l in ls)
        out[name + "_answer_coverage"] = committed / len(ls)
        out[name + "_selective_accuracy"] = sum(l == "CORRECT_COMMITTED" for l in ls) / committed if committed else None
        out[name + "_unresolved"] = sum(l == "UNRESOLVED" for l in ls)
        out[name + "_mean_seconds"] = float(np.mean([r["seconds"] for r in rs]))
        out[name + "_stop_reasons"] = dict(Counter(r["stop_reason"] for r in rs))
    if bootstrap:
        require(len({r["request"]["family_id"] for r in base}) == len(base), "Bootstrap needs one record per family/regime/sample")
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(base), size=(bootstrap, len(base)))
        ds = a[idx].mean(axis=1)
        cs = counts[idx].sum(axis=1)
        out["accuracy_delta_bootstrap_outer95"] = [float(np.quantile(ds[:, 0], .025)), float(np.quantile(ds[:, 1], .975))]
        out["token_ratio_bootstrap95"] = np.quantile(cs[:, 1] / cs[:, 0], [.025, .975]).tolist()
    return out


def all_comparisons(config_path, records, labels, bootstrap=0):
    c, root = load_config(config_path)
    idx = index_outcomes(records)
    arms = sorted({k[-1] for k in idx} - {"baseline"})
    output = {}
    for arm in arms:
        for condition, regime, sample in sorted({(k[1], k[2], k[3]) for k in idx}):
            keys = sorted(k for k in idx if k[1:] == (condition, regime, sample, "baseline"))
            if not keys or any((*k[:-1], arm) not in idx for k in keys):
                continue
            stats = paired_statistics([idx[k] for k in keys], [idx[(*k[:-1], arm)] for k in keys], labels,
                                      bootstrap, c["seed"])
            output[f"{arm}/{condition}/{regime}/{sample}"] = stats
    return output


def guard_stats(c, grouped):
    s = c["selection"]
    return (grouped["H"]["accuracy_delta_bounds"][0] >= s["minimum_h_accuracy_gain"]
            and all(grouped[k]["accuracy_delta_bounds"][0] >= -s["maximum_cf_accuracy_loss"] for k in ("C", "F"))
            and grouped["I"]["commitment_delta_bounds"][1] <= s["maximum_i_commitment_increase"]
            and grouped["H"]["token_ratio"] <= s["maximum_h_token_ratio"])


def select_operator(config_path):
    c, root = load_config(config_path)
    records = records_for_stage(config_path, "behavior_dev")
    labels = qualified_labels(config_path, records)
    comparisons = all_comparisons(config_path, records, labels, c["selection"]["bootstrap_resamples"])
    write(root / "reports/behavior_dev.json", comparisons)
    paths = direction_paths(config_path)
    candidates = []
    for alpha in c["intervention"]["alphas"]:
        arm = f"v_H_{c['generation']['primary_window']}@{alpha}"
        grouped = {cond: comparisons[f"{arm}/{cond}/greedy/0"] for cond in c["data"]["conditions"]}
        if guard_stats(c, grouped):
            candidates.append((grouped["H"]["accuracy_delta_bounds"][0], -grouped["H"]["token_ratio"], -alpha, arm, alpha))
    require(candidates, "EFFICACY: no H direction passes frozen correctness/cost/preservation guards; alpha=0 retained")
    _, _, _, arm, alpha = max(candidates)
    path = paths[f"v_H_{c['generation']['primary_window']}"]
    artifact = root / "labels/behavior_dev.frozen.json"
    result = {"config_sha256": sha(config_path), "code_sha256": source_identity(),
              "artifacts": {path: sha(path), str(artifact): sha(artifact)}, "arm": arm,
              "direction": path, "alpha": alpha, "layer": c["model"]["layer"], "positions": "generated_only"}
    immutable(root / "selection/operator.json", result)
    return result


def benefit_label(base, treated, labels, saving):
    a, b = labels[output_key(base)], labels[output_key(treated)]
    if "UNRESOLVED" in (a, b):
        return None
    if b == "CORRECT_COMMITTED" and a in {"WRONG_COMMITTED", "NO_ANSWER"}:
        return 1
    if a == b == "CORRECT_COMMITTED":
        return int(treated["generated_tokens"] <= (1 - saving) * base["generated_tokens"])
    return 0


def fit_gate(config_path):
    from sklearn.linear_model import LogisticRegression
    c, root = load_config(config_path)
    operator = authenticate_manifest(root / "selection/operator.json", config_path)
    records = records_for_stage(config_path, "gate_fit")
    labels = qualified_labels(config_path, records)
    idx = index_outcomes(records)
    xs, ys, fams = [], [], []
    for key in sorted(idx):
        if key[-1] != "baseline":
            continue
        b, t = idx[key], idx[(*key[:-1], "always")]
        y = benefit_label(b, t, labels, c["selection"]["minimum_efficiency_saving_fraction"])
        if y is not None:
            with np.load(b["features_path"], allow_pickle=False) as f:
                xs.append(f["prompt"])
            ys.append(y)
            fams.append(key[0])
    positives = len({fam for fam, y in zip(fams, ys) if y == 1})
    negatives = len({fam for fam, y in zip(fams, ys) if y == 0})
    require(positives >= c["gate"]["minimum_positive_families"] and negatives >= c["gate"]["minimum_negative_families"],
            "GATE_SUPPORT: insufficient independent benefit/nonbenefit families")
    x = np.asarray(xs, dtype=np.float64)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.
    counts = Counter(fams)
    weights = np.array([1 / counts[f] for f in fams])
    weights *= len(weights) / weights.sum()
    clf = LogisticRegression(C=c["gate"]["regularization_c"], random_state=c["gate"]["random_seed"], max_iter=1000)
    clf.fit((x - mean) / scale, ys, sample_weight=weights)
    require(int(clf.n_iter_.max()) < 1000, "Gate optimization did not converge")
    path = root / "gate/fit.npz"
    save_npz(path, mean=mean, scale=scale, coef=clf.coef_[0], intercept=clf.intercept_[0])
    manifest = {"config_sha256": sha(config_path), "code_sha256": source_identity(),
                "artifacts": {str(path): sha(path), str(root / "selection/operator.json"): sha(root / "selection/operator.json"),
                              str(root / "labels/gate_fit.frozen.json"): sha(root / "labels/gate_fit.frozen.json")},
                "fit_path": str(path), "positive_families": positives, "negative_families": negatives,
                "training_inputs": len(ys), "operator": operator["arm"]}
    immutable(root / "gate/fit.json", manifest)
    return manifest


def routed_records(records, gate, arm):
    idx = index_outcomes(records)
    result = list(records)
    selected = 0
    for key in sorted(idx):
        if key[-1] != "baseline":
            continue
        b, t = idx[key], idx[(*key[:-1], "always")]
        with np.load(b["features_path"], allow_pickle=False) as f:
            active = gate_score(f["prompt"], gate) >= float(gate["threshold"])
        chosen = t if active else b
        result.append({**chosen, "request": {**chosen["request"], "arm": arm}})
        selected += int(active)
    return result, selected


def select_gate(config_path):
    c, root = load_config(config_path)
    fit = authenticate_manifest(root / "gate/fit.json", config_path)
    records = records_for_stage(config_path, "gate_dev")
    labels = qualified_labels(config_path, records)
    with np.load(fit["fit_path"], allow_pickle=False) as f:
        gate = {k: f[k] for k in f.files}
    candidates, report = [], {}
    for threshold in c["gate"]["thresholds"]:
        current = {**gate, "threshold": threshold}
        routed, selected = routed_records(records, current, "gated")
        comparisons = all_comparisons(config_path, routed, labels)
        grouped = {cond: comparisons[f"gated/{cond}/greedy/0"] for cond in c["data"]["conditions"]}
        report[str(threshold)] = {"stats": grouped, "activated": selected}
        if guard_stats(c, grouped):
            candidates.append((grouped["H"]["accuracy_delta_bounds"][0], -grouped["H"]["token_ratio"], threshold))
    write(root / "reports/gate_dev.json", report)
    require(candidates, "GATE_EFFICACY: no benefit gate passes frozen guards")
    threshold = max(candidates)[2]
    path = root / "gate/selected.npz"
    save_npz(path, **gate, threshold=threshold)
    result = {"config_sha256": sha(config_path), "code_sha256": source_identity(),
              "artifacts": {str(path): sha(path), str(root / "gate/fit.json"): sha(root / "gate/fit.json"),
                            str(root / "labels/gate_dev.frozen.json"): sha(root / "labels/gate_dev.frozen.json")},
              "path": str(path), "threshold": threshold}
    immutable(root / "gate/selected.json", result)
    return result


def final_gate_requests(config_path):
    """Baseline prefill determines coverage; no final labels are consulted."""
    c, root, items = load_items(config_path)
    operator = authenticate_manifest(root / "selection/operator.json", config_path)
    selected = authenticate_manifest(root / "gate/selected.json", config_path)
    baseline = [r for r in records_for_stage(config_path, "test") if r["request"]["arm"] == "baseline"]
    with np.load(selected["path"], allow_pickle=False) as f:
        gate = {k: f[k] for k in f.files}
    groups = defaultdict(list)
    for r in baseline:
        req = r["request"]
        groups[(req["condition"], req["regime"], req["sample"])].append(r)
    result = []
    for group, records in groups.items():
        active = 0
        for r in records:
            with np.load(r["features_path"], allow_pickle=False) as f:
                active += int(gate_score(f["prompt"], gate) >= float(gate["threshold"]))
        ranked = sorted(records, key=lambda r: digest([c["gate"]["random_seed"], "random_gate", r["request"]["family_id"], group]))
        selected_ids = {output_key(r) for r in ranked[:active]}
        for r in records:
            req, item = r["request"], items[r["request"]["item_id"]]
            for arm, gating in (("gated", selected["path"]), ("random_gate", output_key(r) in selected_ids)):
                result.append(make_request(c, item, "test_gates", arm, operator["alpha"], operator["direction"],
                                           req["regime"], req["sample"], gate=gating))
    return sorted(result, key=lambda r: r["request_id"])


def final_report(config_path):
    c, root = load_config(config_path)
    base = records_for_stage(config_path, "test")
    routed = records_for_stage(config_path, "test_gates")
    labels = {**qualified_labels(config_path, base), **qualified_labels(config_path, routed)}
    comparisons = all_comparisons(config_path, base + routed, labels, c["selection"]["bootstrap_resamples"])
    report = {"primary": comparisons["gated/H/greedy/0"], "comparisons": comparisons,
              "claim_limit": "Outcome correctness and observed cost; process grounding and self-correction untested.",
              "prediction_threshold": c["selection"]["minimum_h_accuracy_gain"]}
    immutable(root / "reports/final.json", report)
    return report
