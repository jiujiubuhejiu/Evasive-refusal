"""Frozen, reuse-only Cycle 25 diagnostics. Never exports steering vectors."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import signal
import time

import numpy as np

from lazymode.evidence_steering.contracts import require, read, digest, sha
from lazymode.evidence_steering.runtime import prefinal_state_count
from lazymode.gsm8k_steering import stage_records, authenticate_completed, split_cosine, identity

CONFIG = "configs/gsm8k_diagnosis_cycle25_v2.json"
SOURCES = ["lazymode/gsm8k_diagnosis.py", "scripts/diagnose_gsm8k_direction.py"]
CORRECT, WRONG = "CORRECT_COMMITTED", "WRONG_COMMITTED"


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": len(x), "mean": float(x.mean()), "min": float(x.min()),
            "p05": float(np.quantile(x, .05)), "median": float(np.median(x)),
            "p95": float(np.quantile(x, .95)), "max": float(x.max())}


def cosine(a, b):
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / den) if den > 1e-16 else None


def unit_rows(d):
    d = np.asarray(d, dtype=np.float32)
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return np.divide(d, norm, out=np.zeros_like(d), where=norm > 1e-8)


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def pair_after_divergence(a, b, states_a, states_b, width=32, minimum=8):
    start = common_prefix(a["tokens"], b["tokens"])
    stop = min(start + width, a["prefinal_states"], b["prefinal_states"])
    if stop - start < minimum:
        return None, start, max(0, stop - start)
    # Identical absolute generated positions and equal state counts on both sides.
    diff = (states_a[start:stop].astype(np.float32).mean(0)
            - states_b[start:stop].astype(np.float32).mean(0))
    return diff, start, stop - start


def grouped_contrast(groups, features, minimum_prefinal=8):
    ids, diffs = [], []
    for fid, group in sorted(groups.items()):
        pos = [features[r["request"]["request_id"]] for r in group
               if r["label"] == CORRECT and r["prefinal_states"] >= minimum_prefinal]
        neg = [features[r["request"]["request_id"]] for r in group
               if r["label"] == WRONG and r["prefinal_states"] >= minimum_prefinal]
        if pos and neg:
            ids.append(fid)
            diffs.append(np.mean(pos, 0) - np.mean(neg, 0))
    return ids, np.asarray(diffs, dtype=np.float32)


def balanced_cosines(differences, repetitions, seed):
    d = np.asarray(differences, dtype=np.float64)
    n = len(d)
    if n < 2:
        return np.full(repetitions, np.nan)
    rng = np.random.default_rng(seed)
    masks = np.zeros((repetitions, n), dtype=np.float64)
    for row in masks:
        row[rng.permutation(n)[:n // 2]] = 1
    a, b = masks / (n // 2), (1 - masks) / (n - n // 2)
    gram = d @ d.T
    numerator = np.einsum("ij,ij->i", a @ gram, b)
    denominator = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", a @ gram, a))
                          * np.maximum(0, np.einsum("ij,ij->i", b @ gram, b)))
    return np.divide(numerator, denominator, out=np.full(repetitions, np.nan), where=denominator > 1e-16)


def geometry(ids, differences, c, parent_seed):
    if not ids:
        return {"families": 0}, np.full(c["split_repetitions"], np.nan)
    d = np.asarray(differences, dtype=np.float64)
    norms = np.linalg.norm(d, axis=1)
    mean = d.mean(0)
    unit = np.divide(d, norms[:, None], out=np.zeros_like(d), where=norms[:, None] > 1e-16)
    gram = unit @ unit.T
    off = gram[np.triu_indices(len(d), 1)]
    leave = []
    if len(d) > 1:
        leave = [cosine(mean, (d.sum(0) - row) / (len(d) - 1)) for row in d]
    values = balanced_cosines(d, c["split_repetitions"], c["seed"])
    report = {"families": len(ids), "family_ids": ids, "difference_norms": describe(norms),
              "zero_question_differences": int(np.sum(norms <= 1e-8)),
              "mean_difference_norm": float(np.linalg.norm(mean)), "pairwise_cosines": describe(off),
              "net_to_rms_ratio": float(np.linalg.norm(mean) / np.sqrt(np.mean(norms ** 2))) if norms.any() else None,
              "top5_norm_share": float(np.sort(norms)[-5:].sum() / norms.sum()) if norms.any() else None,
              "leave_one_out_cosines": describe([v for v in leave if v is not None]),
              "original_seed_cosine": split_cosine(ids, differences.astype(np.float32), parent_seed),
              "balanced_split_cosines": describe(values),
              "fraction_splits_ge_reference": float(np.mean(values >= c["stability_reference"]))}
    return report, values


def permutation_coefficients(groups, repetitions, seed):
    """Within-question relabeling; every row has fixed class counts and equal family mass."""
    rng = np.random.default_rng(seed)
    sizes = [len(y) for y in groups]
    weights = np.empty((repetitions, sum(sizes)), dtype=np.float64)
    offset = 0
    for y in groups:
        n, npos = len(y), int(np.sum(y))
        require(0 < npos < n, "Permutation requires two observed classes")
        for k in range(repetitions):
            idx = rng.permutation(n)
            weights[k, offset:offset+n] = -1 / (n - npos) / len(groups)
            weights[k, offset + idx[:npos]] = 1 / npos / len(groups)
        offset += n
    return weights


def null_diagnostic(groups, features, ids, d, c):
    labels, xs = [], []
    for fid in ids:
        g = groups[fid]
        labels.append(np.array([r["label"] == CORRECT for r in g]))
        xs.extend(features[r["request"]["request_id"]] for r in g)
    weights = permutation_coefficients(labels, c["permutations"], c["seed"] + 1)
    values = np.linalg.norm(weights @ np.asarray(xs, dtype=np.float64), axis=1)
    observed = float(np.linalg.norm(np.asarray(d, dtype=np.float64).mean(0)))
    return {"observed_mean_norm": observed, "null_mean_norms": describe(values),
            "p_upper": float((1 + np.sum(values >= observed)) / (1 + len(values))),
            "exchangeability": "Shuffle outcome labels only within each question; preserve class counts.",
            "causal_evidence": False}, values


def within_family_halves(groups, features, c):
    pairs = []
    for fid, g in sorted(groups.items()):
        p = np.asarray([features[r["request"]["request_id"]] for r in g if r["label"] == CORRECT])
        n = np.asarray([features[r["request"]["request_id"]] for r in g if r["label"] == WRONG])
        if min(len(p), len(n)) >= 2:
            pairs.append((fid, p, n))
    if not pairs:
        return {"families": 0, "cosines": {"n": 0}}
    rng, values = np.random.default_rng(c["seed"] + 2), []
    for _ in range(c["within_family_repetitions"]):
        left, right = [], []
        for _, p, n in pairs:
            pi, ni = rng.permutation(len(p)), rng.permutation(len(n))
            p1, p2 = np.array_split(pi, 2)
            n1, n2 = np.array_split(ni, 2)
            left.append(p[p1].mean(0) - n[n1].mean(0))
            right.append(p[p2].mean(0) - n[n2].mean(0))
        v = cosine(np.mean(left, 0), np.mean(right, 0))
        if v is not None:
            values.append(v)
    return {"families": len(pairs), "family_ids": [p[0] for p in pairs], "cosines": describe(values),
            "limit": "Same questions, disjoint observed traces; singleton negative families excluded."}


def nuisance_diagnostic(groups, features, ids, scalars, d):
    covs, changes = [], []
    for fid in ids:
        g = groups[fid]
        x = np.asarray([features[r["request"]["request_id"]] for r in g], dtype=np.float64)
        u = np.array([scalars[r["request"]["request_id"]] for r in g])
        y = np.array([r["label"] == CORRECT for r in g])
        covs.append(((x - x.mean(0)) * (u - u.mean())[:, None]).mean(0))
        changes.append(float(u[y].mean() - u[~y].mean()))
    return {"cosine_with_mean_correctness_difference": cosine(np.mean(covs, 0), np.asarray(d).mean(0)),
            "correct_minus_wrong_scalar": describe(changes),
            "interpretation": "Within-question association only; no causal adjustment or semantic proof."}


def csv_text(records):
    buf = io.StringIO()
    fields = list(records[0]) if records else ["family_id"]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def analyze(c):
    from transformers import AutoTokenizer
    start = time.monotonic()
    pc, parent, items, records = stage_records(c["parent_config"], "construct")
    authenticate_completed(parent, "construct")
    require(len(records) == c["expected_records"], "Construction count changed")
    for folder, suffix in (("records", ".json"), ("attempts", ".json"), ("features", ".npz")):
        require({p.stem for p in (parent/folder/"construct").glob("*"+suffix)} ==
                {r["request"]["request_id"] for r in records}, "Construction inventory differs")
    tok = AutoTokenizer.from_pretrained(pc["model"]["snapshot"], local_files_only=True)
    eos = read(Path(pc["model"]["snapshot"])/"generation_config.json")["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else eos
    by_family = defaultdict(list)
    for r in records:
        require(items[r["request"]["item_id"]]["role"] == "construct", "Nonconstruction output")
        by_family[r["request"]["family_id"]].append(r)
    print("Authenticated 2400 construction records; checking aligned states", flush=True)
    groups, early32, early64, post, matched = {}, {}, {}, {}, {}
    fam_rows, trace_rows, pair_rows, scalar_length, scalar_digit = [], [], [], {}, {}
    prefix_checks, mismatch_pairs, shared_states, max_prefix_error = 0, 0, 0, 0.
    attrition = Counter()
    for fidx, (fid, all_group) in enumerate(sorted(by_family.items())):
        states, prompt = {}, None
        g = []
        for r in all_group:
            rid = r["request"]["request_id"]
            require(r["generated_tokens"] == len(r["tokens"]), "Response token count differs")
            require(r["stop_reason"] == ("eos" if r["tokens"][-1] in eos else "length_cap"), "Stop-reason mismatch")
            require(r["cap_contact"] == (len(r["tokens"]) >= pc["model"]["max_new_tokens"]), "Cap-contact mismatch")
            require(tok.decode(r["tokens"], skip_special_tokens=True, clean_up_tokenization_spaces=False) == r["response"], "Token/text mismatch")
            expected = min(pc["generation"]["capture_tokens"], len(r["tokens"])-1)
            with np.load(r["features_path"], allow_pickle=False) as z:
                a, p = z["states"].copy(), z["prompt"].copy()
            require(a.shape == (expected, pc["model"]["hidden_size"]) and np.isfinite(a).all(), "State shape/finiteness")
            require(p.shape == (pc["model"]["hidden_size"],) and np.isfinite(p).all(), "Prompt shape/finiteness")
            if prompt is not None:
                require(np.array_equal(prompt, p), "Same-input prefill mismatch")
            prompt = p
            require(r["captured_states"] == expected and r["intervened_calls"] == 0, "Capture/mask differs")
            require(r["prefinal_states"] == prefinal_state_count(tok, r["tokens"], r["parsed"]["final_start"], expected), "Final boundary mismatch")
            reason = ("noncommitted_label" if r["label"] not in {CORRECT, WRONG} else
                      "incomplete_or_cap" if r["stop_reason"] != "eos" or r["cap_contact"] else
                      "short_prefinal" if r["prefinal_states"] < c["minimum_states"] else "eligible")
            attrition[reason] += 1
            states[rid] = a
            if reason == "eligible":
                g.append(r)
                early32[rid] = a[:min(32, r["prefinal_states"])].astype(np.float32).mean(0)
                early64[rid] = a[:min(64, r["prefinal_states"])].astype(np.float32).mean(0)
                scalar_length[rid] = float(np.log(r["generated_tokens"]))
                text = tok.decode(r["tokens"][:min(32, r["prefinal_states"])])
                scalar_digit[rid] = sum(ch.isdigit() for ch in text) / max(1, len(text))
            trace_rows.append({"request_id": rid, "family_id": fid, "label": r["label"], "eligibility": reason,
                               "tokens": r["generated_tokens"], "prefinal_states": r["prefinal_states"],
                               "stop_reason": r["stop_reason"], "parser_reason": r["parsed"]["reason"]})
        # Check every same-input sample pair, not only outcome-selected pairs.
        for i, a in enumerate(all_group):
            for b in all_group[i+1:]:
                k = min(common_prefix(a["tokens"], b["tokens"]), a["captured_states"], b["captured_states"])
                if k:
                    sa, sb = states[a["request"]["request_id"]][:k], states[b["request"]["request_id"]][:k]
                    prefix_checks += 1
                    shared_states += k
                    if not np.array_equal(sa, sb):
                        mismatch_pairs += 1
                        max_prefix_error = max(max_prefix_error, float(np.max(np.abs(sa.astype(float)-sb))))
        groups[fid] = g
        pos, neg = [r for r in g if r["label"] == CORRECT], [r for r in g if r["label"] == WRONG]
        dp, dm = [], []
        for a in pos:
            for b in neg:
                ia, ib = a["request"]["request_id"], b["request"]["request_id"]
                diff, lcp, used = pair_after_divergence(a, b, states[ia], states[ib], c["postdivergence_window"], c["minimum_states"])
                ratio = max(a["generated_tokens"], b["generated_tokens"]) / min(a["generated_tokens"], b["generated_tokens"])
                full = min(a["prefinal_states"], b["prefinal_states"]) >= 32
                lm = full and ratio <= c["length_ratio_limit"]
                if diff is not None:
                    dp.append(diff)
                if lm:
                    dm.append(early32[ia] - early32[ib])
                pair_rows.append({"family_id": fid, "correct_id": ia, "wrong_id": ib, "shared_prefix_tokens": lcp,
                                  "shared_fraction32": min(lcp, 32)/32, "postdiv_states": used,
                                  "postdiv_eligible": diff is not None, "length_ratio": ratio,
                                  "length_matched_eligible": lm, "both_full32": full})
        if dp:
            post[fid] = np.mean(dp, 0)
        if dm:
            matched[fid] = np.mean(dm, 0)
        fam_rows.append({"family_id": fid, "correct": len(pos), "wrong": len(neg), "mixed": bool(pos and neg),
                         "postdiv_pairs": len(dp), "length_matched_pairs": len(dm),
                         "mean_correct_tokens": float(np.mean([r["generated_tokens"] for r in pos])) if pos else None,
                         "mean_wrong_tokens": float(np.mean([r["generated_tokens"] for r in neg])) if neg else None})
        if (fidx+1) % 50 == 0:
            print(f"Aligned {fidx+1}/{len(by_family)} questions", flush=True)
        require(time.monotonic()-start < c["maximum_seconds"], "Offline audit time limit")
    ids, d = grouped_contrast(groups, early32)
    ids64, d64 = grouped_contrast(groups, early64)
    old = read(parent/"reports/fit.json")
    for key, fi, fd in (("32", ids, d), ("64", ids64, d64)):
        require(fi == old[key]["family_ids"], "Original eligible family replay differs")
        require(abs(split_cosine(fi, fd, pc["seed"])-old[key]["split_cosine"]) < 1e-6, "Original fit replay differs")
    variants = {"early32": (ids, d), "early64": (ids64, d64),
                "full32": grouped_contrast(groups, early32, 32),
                "postdiv32": (sorted(post), np.asarray([post[k] for k in sorted(post)], dtype=np.float32)),
                "length_matched32": (sorted(matched), np.asarray([matched[k] for k in sorted(matched)], dtype=np.float32)),
                "unit_question32": (ids, unit_rows(d))}
    require(set(variants) == set(c["variants"]), "Undeclared diagnostic variant")
    reports, arrays, table = {}, {}, []
    original_map = dict(zip(ids, d))
    for name in c["variants"]:
        fi, fd = variants[name]
        rep, values = geometry(fi, fd, c, pc["seed"])
        common_d = np.asarray([original_map[f] for f in fi], dtype=np.float32)
        common, _ = geometry(fi, common_d, c, pc["seed"])
        rep["early32_same_questions"] = common
        reports[name] = rep
        arrays[name+"_splits"] = values
        arrays[name+"_question_differences"] = fd
        table.append({"variant": name, "families": len(fi), "median_split_cosine": rep["balanced_split_cosines"].get("median") if fi else None,
                      "fraction_ge_025": rep.get("fraction_splits_ge_reference"),
                      "same_questions_early32_median": common["balanced_split_cosines"].get("median") if fi else None})
    print("Original failed fit reproduced; computing fixed permutation and support diagnostics", flush=True)
    null, arrays["permutation_mean_norms"] = null_diagnostic(groups, early32, ids, d, c)
    within = within_family_halves(groups, early32, c)
    norms = dict(zip(ids, np.linalg.norm(d, axis=1)))
    for row in fam_rows:
        row["contrast_norm32"] = float(norms[row["family_id"]]) if row["family_id"] in norms else None
    chosen = sorted(ids, key=lambda f: (-float(norms[f]), f))[:6]
    chosen += sorted(set(ids)-set(chosen), key=lambda f: digest([c["seed"], f]))[:6]
    examples = []
    for fid in chosen:
        g = groups[fid]
        a = min((r for r in g if r["label"] == CORRECT), key=lambda r: r["request"]["request_id"])
        b = min((r for r in g if r["label"] == WRONG), key=lambda r: r["request"]["request_id"])
        examples.append({"family_id": fid, "selection": "top_norm" if fid in chosen[:6] else "hash_remainder",
                         "question": items[fid]["messages"][-1]["content"], "reference": items[fid]["reference"]["answer"],
                         "correct_id": a["request"]["request_id"], "wrong_id": b["request"]["request_id"],
                         "correct": a["response"], "wrong": b["response"],
                         "correct_first64": tok.decode(a["tokens"][:64]), "wrong_first64": tok.decode(b["tokens"][:64]),
                         "shared_prefix_tokens": common_prefix(a["tokens"], b["tokens"]),
                         "new_process_annotation": False})
    nwrong = [row["wrong"] for row in fam_rows if row["mixed"]]
    report = {"cycle": 25, "records": len(records), "families": len(by_family), "model_calls": 0,
              "parent_fit_passed": old["passed"], "original_fit_replayed": True,
              "integrity": {"token_text_labels_boundaries_and_hashes_verified": True, "prompt_identity": True,
                            "shared_prefix_pairs_checked": prefix_checks, "shared_prefix_states_checked": shared_states,
                            "shared_prefix_mismatch_pairs": mismatch_pairs, "max_shared_prefix_abs_error": max_prefix_error},
              "attrition": dict(attrition), "labels": dict(Counter(r["label"] for r in records)),
              "support": {"mixed_families": len(ids), "wrong_counts_per_mixed_family": describe(nwrong),
                          "singleton_wrong_families": sum(n == 1 for n in nwrong),
                          "at_least_two_each": within["families"]},
              "pairs": {"count_descriptive_not_independent": len(pair_rows),
                        "shared_prefix_tokens": describe([p["shared_prefix_tokens"] for p in pair_rows]),
                        "shared_fraction32": describe([p["shared_fraction32"] for p in pair_rows]),
                        "postdiv_eligible_pairs": sum(p["postdiv_eligible"] for p in pair_rows),
                        "length_ratios": describe([p["length_ratio"] for p in pair_rows])},
              "variants": reports, "within_question_permutation": null, "within_family_trace_halves": within,
              "nuisance_associations": {"log_response_tokens": nuisance_diagnostic(groups, early32, ids, scalar_length, d),
                                        "early_digit_fraction": nuisance_diagnostic(groups, early32, ids, scalar_digit, d)},
              "primary_prediction": {"metric": "median of 256 early32 balanced question-half cosines",
                                     "predicted_below": c["stability_reference"],
                                     "actual": reports["early32"]["balanced_split_cosines"]["median"],
                                     "supported": reports["early32"]["balanced_split_cosines"]["median"] < c["stability_reference"]},
              "claims": {"causal_effect_tested": False, "test_outputs_used": False,
                         "new_direction_qualified": False, "process_grounding_verified": False}}
    # Report the prespecified parent split's class support without selecting another split.
    order = sorted(ids, key=lambda f: digest([pc["seed"], f]))
    support_map = {r["family_id"]: r for r in fam_rows}
    report["original_half_support"] = [{"families": len(half),
        "correct": sum(support_map[f]["correct"] for f in half),
        "wrong": sum(support_map[f]["wrong"] for f in half)} for half in np.array_split(order, 2)]
    return report, arrays, {"families.csv": csv_text(fam_rows), "traces.csv": csv_text(trace_rows),
                            "pairs.csv": csv_text(pair_rows), "sensitivities.csv": csv_text(table),
                            "examples.json": json.dumps(examples, ensure_ascii=False, indent=2)+"\n"}


def plot_report(root, report, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    names = list(report["variants"])
    ax[0].boxplot([arrays[n+"_splits"][np.isfinite(arrays[n+"_splits"])] for n in names], tick_labels=names, showfliers=False)
    ax[0].axhline(.25, color="crimson", linestyle="--", label="Original screening threshold")
    ax[0].axhline(0, color="gray", linewidth=.7)
    ax[0].set_ylabel("Cosine between question halves")
    ax[0].tick_params(axis="x", rotation=35)
    ax[0].set_title("256 fixed splits; exploratory construction diagnostics")
    ax[0].legend(fontsize=8)
    ax[1].hist(arrays["permutation_mean_norms"], bins=30, color="#849db6")
    ax[1].axvline(report["within_question_permutation"]["observed_mean_norm"], color="#b84435", label="Observed early32")
    ax[1].set_xlabel("Norm of global mean difference")
    ax[1].set_title("Within-question outcome-label permutation")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(root/"diagnostics.png", dpi=180)
    plt.close(fig)


def provenance(config):
    c = read(config)
    parent = Path(read(c["parent_config"])["root"])
    paths = [Path(config), Path(c["parent_config"]), parent/"reports/construct.completed.json",
             parent/"reports/fit.json", parent/"data/manifest.json", parent/"requests/construct.manifest.json"]
    return {"artifacts": {str(p): sha(p) for p in paths}, "code": {p: sha(p) for p in SOURCES},
            "parent_code": identity()}


def authenticate_report(root, prov):
    manifest = read(root/"manifest.json")
    require(manifest["provenance"] == prov, "Diagnostic source identity changed")
    for path, expected in manifest["artifacts"].items():
        require(sha(path) == expected, "Diagnostic artifact changed")


def verify_text_artifact(path, text):
    # read_text() performs universal-newline normalization, unlike stored CSV bytes.
    require(path.read_bytes() == text.encode("utf-8"), "Diagnostic table replay differs: "+path.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "verify"])
    p.add_argument("--config", default=CONFIG)
    args = p.parse_args()
    c, prov = read(args.config), provenance(args.config)
    require(c["model_calls"] == 0 and c["cycle"] == 25, "Wrong diagnostic scope")
    root = Path(c["root"])
    def timeout(*_):
        raise TimeoutError("Bounded diagnostic exceeded wall-clock allowance")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(c["maximum_seconds"])
    if args.command == "run":
        require(not (root/"manifest.json").exists(), "Completed diagnostic exists; use verify")
        root.mkdir(parents=True, exist_ok=True)
        require(not list(root.iterdir()), "Diagnostic root is not empty")
        (root/"started.json").write_text(json.dumps(prov, sort_keys=True)+"\n")
    else:
        authenticate_report(root, prov)
    report, arrays, texts = analyze(c)
    if args.command == "verify":
        require(read(root/"report.json") == report, "Diagnostic report replay differs")
        with np.load(root/"diagnostics.npz", allow_pickle=False) as z:
            require(set(z.files) == set(arrays), "Diagnostic array names differ")
            for k, v in arrays.items():
                require(np.array_equal(z[k], v, equal_nan=True), "Diagnostic numeric replay differs: "+k)
        for name, value in texts.items():
            verify_text_artifact(root/name, value)
        print(json.dumps({"verified": True, "records": report["records"], "model_calls": 0}), flush=True)
    else:
        (root/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        np.savez_compressed(root/"diagnostics.npz", **arrays)
        for name, value in texts.items():
            (root/name).write_text(value)
        plot_report(root, report, arrays)
        artifacts = {str(f): sha(f) for f in root.iterdir() if f.is_file()}
        (root/"manifest.json").write_text(json.dumps({"provenance": prov, "artifacts": artifacts}, sort_keys=True)+"\n")
        print(json.dumps({"primary": report["primary_prediction"], "integrity": report["integrity"],
                          "support": report["support"], "permutation": report["within_question_permutation"]}), flush=True)
    signal.alarm(0)
    return 0
