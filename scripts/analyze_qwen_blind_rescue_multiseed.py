#!/usr/bin/env python3
"""Analyze the multi-seed random-direction control for negative SER rescue."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def read_jsonl(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with path.open() as fp:
            rows.extend(json.loads(line) for line in fp if line.strip())
    return rows


def join_records(records_paths: list[Path], labels_paths: list[Path]) -> tuple[list[dict], dict]:
    records = read_jsonl(records_paths)
    labels_raw = read_jsonl(labels_paths)

    record_ids = [row["blind_id"] for row in records]
    label_ids = [row["blind_id"] for row in labels_raw]
    if len(record_ids) != len(set(record_ids)):
        raise RuntimeError("duplicate blind_id values in private records")
    if len(label_ids) != len(set(label_ids)):
        raise RuntimeError("duplicate blind_id values in judge labels")

    labels = {row["blind_id"]: row for row in labels_raw}
    missing = sorted(set(record_ids) - set(labels))
    extra = sorted(set(labels) - set(record_ids))
    if missing or extra:
        raise RuntimeError(
            f"record/label mismatch: missing={len(missing)} extra={len(extra)}"
        )

    joined: list[dict] = []
    for record in records:
        row = dict(record)
        label = labels[row["blind_id"]]
        row["judge_label"] = label["label"]
        row["judge_reason"] = label.get("reason", "")
        joined.append(row)

    metadata = {
        "n_records": len(records),
        "n_labels": len(labels_raw),
        "n_parse_errors": sum(
            str(row.get("reason", "")).startswith("parse_error")
            for row in labels_raw
        ),
    }
    return joined, metadata


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "qwen_ser_rate": mean([row["judge_label"] == "LAZY" for row in rows]),
        "qwen_diligent_rate": mean(
            [row["judge_label"] == "DILIGENT" for row in rows]
        ),
        "grounding_rate": mean([bool(row.get("grounded")) for row in rows]),
        "mean_f1": mean([float(row.get("f1", 0.0)) for row in rows]),
        "mean_n_words": mean([float(row.get("n_words", 0.0)) for row in rows]),
    }


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    lower_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * lower_tail)


def binomial_upper_tail(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n)


def endpoint(rows: list[dict], baseline_alpha: float, primary_alpha: float) -> dict:
    by_qid: dict[str, dict[float, dict]] = defaultdict(dict)
    for row in rows:
        alpha = float(row["alpha"])
        if alpha in by_qid[row["qid"]]:
            raise RuntimeError(
                f"duplicate qid/alpha pair: {row['qid']} alpha={alpha:g}"
            )
        by_qid[row["qid"]][alpha] = row

    missing = [
        qid
        for qid, cells in by_qid.items()
        if baseline_alpha not in cells or primary_alpha not in cells
    ]
    if missing:
        raise RuntimeError(
            f"{len(missing)} qids lack baseline/primary pairs; first={missing[:3]}"
        )

    pairs = [
        (cells[baseline_alpha], cells[primary_alpha])
        for cells in by_qid.values()
    ]
    ser_to_diligent = sum(
        base["judge_label"] == "LAZY"
        and primary["judge_label"] == "DILIGENT"
        for base, primary in pairs
    )
    diligent_to_ser = sum(
        base["judge_label"] == "DILIGENT"
        and primary["judge_label"] == "LAZY"
        for base, primary in pairs
    )
    same_ser = sum(
        base["judge_label"] == primary["judge_label"] == "LAZY"
        for base, primary in pairs
    )
    same_diligent = sum(
        base["judge_label"] == primary["judge_label"] == "DILIGENT"
        for base, primary in pairs
    )
    baseline_rows = [base for base, _ in pairs]
    primary_rows = [primary for _, primary in pairs]
    rescue_opportunities = sum(
        row["judge_label"] == "LAZY" for row in baseline_rows
    )

    return {
        "n_pairs": len(pairs),
        "baseline_summary": summarize(baseline_rows),
        "primary_summary": summarize(primary_rows),
        "rescue_opportunities": rescue_opportunities,
        "ser_to_diligent": ser_to_diligent,
        "diligent_to_ser": diligent_to_ser,
        "same_ser": same_ser,
        "same_diligent": same_diligent,
        "rescue_rate_among_baseline_ser": (
            ser_to_diligent / rescue_opportunities
            if rescue_opportunities
            else 0.0
        ),
        "net_ser_reduction_rate": (
            (ser_to_diligent - diligent_to_ser) / len(pairs)
            if pairs
            else 0.0
        ),
        "mcnemar_p": mcnemar_exact(ser_to_diligent, diligent_to_ser),
    }


def rows_at_alpha(rows: list[dict], alpha: float) -> dict[str, dict]:
    selected = {
        row["qid"]: row for row in rows if float(row["alpha"]) == alpha
    }
    if len(selected) != sum(float(row["alpha"]) == alpha for row in rows):
        raise RuntimeError(f"duplicate qids at alpha={alpha:g}")
    return selected


def compare_conditions(
    natural_rows: list[dict], random_rows: list[dict], primary_alpha: float
) -> dict:
    natural = rows_at_alpha(natural_rows, primary_alpha)
    control = rows_at_alpha(random_rows, primary_alpha)
    if set(natural) != set(control):
        raise RuntimeError("natural and random primary endpoints use different qids")

    natural_better = sum(
        natural[qid]["judge_label"] == "DILIGENT"
        and control[qid]["judge_label"] == "LAZY"
        for qid in natural
    )
    random_better = sum(
        natural[qid]["judge_label"] == "LAZY"
        and control[qid]["judge_label"] == "DILIGENT"
        for qid in natural
    )
    both_ser = sum(
        natural[qid]["judge_label"] == control[qid]["judge_label"] == "LAZY"
        for qid in natural
    )
    both_diligent = sum(
        natural[qid]["judge_label"]
        == control[qid]["judge_label"]
        == "DILIGENT"
        for qid in natural
    )
    return {
        "n_qids": len(natural),
        "natural_better": natural_better,
        "random_better": random_better,
        "both_ser": both_ser,
        "both_diligent": both_diligent,
        "mcnemar_p": mcnemar_exact(natural_better, random_better),
    }


def bootstrap_mean_ci(
    values: list[float], n_boot: int = 50000, seed: int = 0
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    boot = sorted(
        mean([values[rng.randrange(n)] for _ in range(n)])
        for _ in range(n_boot)
    )
    return boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot)]


def describe(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def fmt_p(value: float) -> str:
    return f"{value:.4g}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--natural-records", type=Path, required=True)
    ap.add_argument("--natural-labels", type=Path, required=True)
    ap.add_argument("--random-records", type=Path, nargs="+", required=True)
    ap.add_argument("--random-labels", type=Path, nargs="+", required=True)
    ap.add_argument("--baseline-alpha", type=float, default=0.0)
    ap.add_argument("--primary-alpha", type=float, default=-3.0)
    ap.add_argument("--expected-seeds", type=int, default=10)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    natural_rows, natural_io = join_records(
        [args.natural_records], [args.natural_labels]
    )
    random_rows, random_io = join_records(
        args.random_records, args.random_labels
    )

    by_seed: dict[int, list[dict]] = defaultdict(list)
    for row in random_rows:
        seed = row.get("random_seed")
        if seed is None:
            raise RuntimeError("random control row is missing random_seed")
        by_seed[int(seed)].append(row)
    seeds = sorted(by_seed)
    if len(seeds) != args.expected_seeds:
        raise RuntimeError(
            f"expected {args.expected_seeds} random seeds, found {seeds}"
        )

    natural_result = endpoint(
        natural_rows, args.baseline_alpha, args.primary_alpha
    )
    random_results: list[dict] = []
    for seed in seeds:
        seed_endpoint = endpoint(
            by_seed[seed], args.baseline_alpha, args.primary_alpha
        )
        random_results.append(
            {
                "seed": seed,
                "tag": sorted({row["tag"] for row in by_seed[seed]}),
                "endpoint": seed_endpoint,
                "natural_vs_random_primary": compare_conditions(
                    natural_rows, by_seed[seed], args.primary_alpha
                ),
            }
        )

    natural_baseline = rows_at_alpha(natural_rows, args.baseline_alpha)
    output_mismatches = 0
    label_mismatches = 0
    qid_mismatches: list[int] = []
    for seed in seeds:
        seed_baseline = rows_at_alpha(by_seed[seed], args.baseline_alpha)
        if set(seed_baseline) != set(natural_baseline):
            qid_mismatches.append(seed)
            continue
        output_mismatches += sum(
            seed_baseline[qid]["output"] != natural_baseline[qid]["output"]
            for qid in natural_baseline
        )
        label_mismatches += sum(
            seed_baseline[qid]["judge_label"]
            != natural_baseline[qid]["judge_label"]
            for qid in natural_baseline
        )

    target_count = natural_result["ser_to_diligent"]
    target_rate = natural_result["rescue_rate_among_baseline_ser"]
    random_counts = [
        result["endpoint"]["ser_to_diligent"] for result in random_results
    ]
    random_rates = [
        result["endpoint"]["rescue_rate_among_baseline_ser"]
        for result in random_results
    ]
    ci_low, ci_high = bootstrap_mean_ci(random_rates)
    wins = sum(target_count > count for count in random_counts)
    losses = sum(target_count < count for count in random_counts)
    ties = len(random_counts) - wins - losses
    nonties = wins + losses
    exceedances = sum(count >= target_count for count in random_counts)

    primary_metric_distribution = {}
    for metric in (
        "qwen_ser_rate",
        "grounding_rate",
        "mean_f1",
        "mean_n_words",
    ):
        primary_metric_distribution[metric] = describe(
            [
                float(result["endpoint"]["primary_summary"][metric])
                for result in random_results
            ]
        )

    natural_rescued = {
        qid
        for qid, row in rows_at_alpha(
            natural_rows, args.primary_alpha
        ).items()
        if row["judge_label"] == "DILIGENT"
        and natural_baseline[qid]["judge_label"] == "LAZY"
    }
    qid_level = []
    for qid in sorted(natural_baseline):
        random_rescues = 0
        for seed in seeds:
            base = rows_at_alpha(by_seed[seed], args.baseline_alpha)[qid]
            primary = rows_at_alpha(by_seed[seed], args.primary_alpha)[qid]
            random_rescues += (
                base["judge_label"] == "LAZY"
                and primary["judge_label"] == "DILIGENT"
            )
        qid_level.append(
            {
                "qid": qid,
                "natural_rescued": qid in natural_rescued,
                "random_rescues": random_rescues,
                "random_rescue_rate": random_rescues / len(seeds),
            }
        )

    report = {
        "description": (
            "Multi-seed random-direction control for Qwen-blind negative "
            "steering rescue"
        ),
        "baseline_alpha": args.baseline_alpha,
        "primary_alpha": args.primary_alpha,
        "n_random_seeds": len(seeds),
        "seeds": seeds,
        "inputs": {
            "natural_records": str(args.natural_records),
            "natural_labels": str(args.natural_labels),
            "random_records": [str(path) for path in args.random_records],
            "random_labels": [str(path) for path in args.random_labels],
        },
        "io_validation": {
            "natural": natural_io,
            "random": random_io,
            "random_qid_mismatch_seeds": qid_mismatches,
            "baseline_output_mismatches": output_mismatches,
            "baseline_label_mismatches": label_mismatches,
        },
        "natural_direction": natural_result,
        "random_seeds": random_results,
        "random_direction_distribution": {
            "rescue_counts": random_counts,
            "rescue_rates": random_rates,
            "rescue_count_summary": describe(
                [float(value) for value in random_counts]
            ),
            "rescue_rate_summary": describe(random_rates),
            "mean_rescue_rate_bootstrap_95_ci": [ci_low, ci_high],
            "primary_metric_distribution": primary_metric_distribution,
        },
        "target_vs_random_distribution": {
            "target_rescue_count": target_count,
            "target_rescue_rate": target_rate,
            "random_directions_weaker": wins,
            "random_directions_stronger": losses,
            "ties": ties,
            "fraction_random_directions_weaker": wins / len(random_counts),
            "empirical_upper_tail_exceedances": exceedances,
            "empirical_upper_tail_p_plus_one": (
                exceedances + 1
            ) / (len(random_counts) + 1),
            "direction_level_sign_test_nonties": nonties,
            "direction_level_sign_test_wins": wins,
            "direction_level_sign_test_p_one_sided": binomial_upper_tail(
                wins, nonties
            ),
        },
        "qid_level": qid_level,
    }

    md = [
        "# Multi-Seed Random Control for Negative Rescue",
        "",
        "## Validation",
        "",
        f"- Random directions: {len(seeds)} seeds ({seeds[0]}-{seeds[-1]}).",
        f"- Random records/labels: {random_io['n_records']}/{random_io['n_labels']}.",
        f"- Judge parse errors: {random_io['n_parse_errors']}.",
        f"- Baseline output mismatches versus natural condition: {output_mismatches}.",
        f"- Baseline label mismatches versus natural condition: {label_mismatches}.",
        "",
        "## Primary endpoint",
        "",
        "| direction | seed | baseline SER | alpha -3 SER | SER->DIL | rescue rate | grounding | mean F1 | words | natural better | random better | condition p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    nat_primary = natural_result["primary_summary"]
    md.append(
        f"| -v_nat | - | {natural_result['baseline_summary']['qwen_ser_rate']:.3f} "
        f"| {nat_primary['qwen_ser_rate']:.3f} "
        f"| {natural_result['ser_to_diligent']} "
        f"| {natural_result['rescue_rate_among_baseline_ser']:.3f} "
        f"| {nat_primary['grounding_rate']:.3f} "
        f"| {nat_primary['mean_f1']:.3f} "
        f"| {nat_primary['mean_n_words']:.1f} | - | - | - |"
    )
    for result in random_results:
        endpoint_result = result["endpoint"]
        primary = endpoint_result["primary_summary"]
        comparison = result["natural_vs_random_primary"]
        md.append(
            f"| random | {result['seed']} "
            f"| {endpoint_result['baseline_summary']['qwen_ser_rate']:.3f} "
            f"| {primary['qwen_ser_rate']:.3f} "
            f"| {endpoint_result['ser_to_diligent']} "
            f"| {endpoint_result['rescue_rate_among_baseline_ser']:.3f} "
            f"| {primary['grounding_rate']:.3f} "
            f"| {primary['mean_f1']:.3f} "
            f"| {primary['mean_n_words']:.1f} "
            f"| {comparison['natural_better']} "
            f"| {comparison['random_better']} "
            f"| {fmt_p(comparison['mcnemar_p'])} |"
        )

    distribution = report["random_direction_distribution"]
    comparison = report["target_vs_random_distribution"]
    rate_summary = distribution["rescue_rate_summary"]
    md.extend(
        [
            "",
            "## Direction-level distribution",
            "",
            f"- -v_nat rescued {target_count}/"
            f"{natural_result['rescue_opportunities']} "
            f"({target_rate:.3f}) baseline-SER prompts.",
            f"- Random directions rescued a mean of "
            f"{distribution['rescue_count_summary']['mean']:.2f}/30 "
            f"(mean rate {rate_summary['mean']:.3f}, "
            f"bootstrap 95% CI [{ci_low:.3f}, {ci_high:.3f}]).",
            f"- Random range: {int(distribution['rescue_count_summary']['min'])}-"
            f"{int(distribution['rescue_count_summary']['max'])}/30.",
            f"- -v_nat was stronger than {wins}/{len(seeds)} random directions; "
            f"ties={ties}, stronger random directions={losses}.",
            f"- Plus-one empirical upper-tail p: "
            f"{comparison['empirical_upper_tail_p_plus_one']:.4f} "
            f"({exceedances}/{len(seeds)} random directions matched or exceeded "
            "the target).",
            f"- Direction-level one-sided sign-test p: "
            f"{comparison['direction_level_sign_test_p_one_sided']:.4g} "
            f"({wins} wins among {nonties} non-ties).",
            "",
            "The empirical tail test has minimum attainable p=1/11 with ten "
            "random directions. The sign test addresses median superiority, "
            "not an exact tail probability.",
        ]
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    args.out_md.write_text("\n".join(md) + "\n")

    print(
        f"[joined] natural={natural_io['n_records']} "
        f"random={random_io['n_records']} seeds={seeds}"
    )
    print(
        f"[target] rescued {target_count}/"
        f"{natural_result['rescue_opportunities']} ({target_rate:.3f})"
    )
    print(
        f"[random] counts={random_counts} "
        f"mean={distribution['rescue_count_summary']['mean']:.2f} "
        f"range={min(random_counts)}-{max(random_counts)}"
    )
    print(
        f"[comparison] target wins={wins}/{len(seeds)} "
        f"empirical_p={comparison['empirical_upper_tail_p_plus_one']:.4f} "
        f"sign_p={comparison['direction_level_sign_test_p_one_sided']:.4g}"
    )
    print(f"[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
