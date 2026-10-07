#!/usr/bin/env python3
"""Deterministic design arithmetic only: no models, data outcomes, or simulation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binom


ALPHA = 0.05
EXTRA_COST_BOUND = 1024 + 3
DESIGN_GAIN = 0.02
DESIGN_DISCORDANCE = 0.10
DESIGN_CAPPED_SAVING = 100.0
ROOT_GRID = (512, 1024, 1536, 2048, 2304, 2560)


def exact_paired_power(n, gain, discordance):
    """Sum the one-sided exact McNemar rejection probability over discordances.

    Assumes iid root pairs: P(D=+1)=(r+delta)/2, P(D=-1)=(r-delta)/2.
    This is a design scenario, not an estimate from historical or live outputs.
    """
    if not 0 < discordance <= 1 or abs(gain) > discordance:
        raise ValueError("Invalid paired outcome probabilities")
    m = np.arange(n + 1)
    critical = binom.ppf(1 - ALPHA, m, 0.5).astype(int) + 1
    conditional = binom.sf(critical - 1, m, (discordance + gain) / (2 * discordance))
    return float(np.dot(binom.pmf(m, n, discordance), conditional))


def design_report():
    rows = []
    for n in ROOT_GRID:
        radius = EXTRA_COST_BOUND * math.sqrt(2 * math.log(1 / ALPHA) / n)
        distance = DESIGN_CAPPED_SAVING - radius
        cost_power_lower = (
            -math.expm1(-n * distance**2 / (2 * EXTRA_COST_BOUND**2))
            if distance > 0 else 0.0
        )
        accuracy_power = exact_paired_power(n, DESIGN_GAIN, DESIGN_DISCORDANCE)
        rows.append({
            "n_independent_final_roots": n,
            "accuracy_power_gain02_discordance04": exact_paired_power(n, DESIGN_GAIN, 0.04),
            "accuracy_power_gain02_discordance10": accuracy_power,
            "accuracy_power_gain02_discordance20": exact_paired_power(n, DESIGN_GAIN, 0.20),
            "accuracy_null_size_discordance10": exact_paired_power(n, 0, DESIGN_DISCORDANCE),
            "cost_one_sided_95_radius_tokens": radius,
            "cost_power_lower_if_expected_capped_saving_ge100": cost_power_lower,
            "joint_power_lower_design_scenario": max(0, accuracy_power + cost_power_lower - 1),
        })
    selected = next(row for row in rows if row["joint_power_lower_design_scenario"] >= 0.8)
    n = selected["n_independent_final_roots"]
    # Deterministic mathematical edge checks, not model-behavior tests.
    checks = {
        "no_discordance_p_value_one": float(binom.sf(-1, 0, 0.5)) == 1.0,
        "five_repairs_zero_harms_p_value": float(binom.sf(4, 5, 0.5)),
        "null_size_at_most_alpha_on_grid": all(
            row["accuracy_null_size_discordance10"] <= ALPHA for row in rows
        ),
        "maximum_calls": 16 + 16 * 2 * 2 + 8 + 256 + 256 * 2 * 4 + n + n * 2,
        "maximum_distinct_roots": 16 + 256 + n,
        "calls_before_final": 16 + 16 * 2 * 2 + 8 + 256 + 256 * 2 * 4,
    }
    assert checks["no_discordance_p_value_one"]
    assert checks["five_repairs_zero_harms_p_value"] == 0.03125
    assert checks["null_size_at_most_alpha_on_grid"]
    assert n == 2304 and checks["maximum_calls"] == 9304
    return {
        "scope": "Prospective deterministic design calculation; zero subject calls, outcome reads, or random simulations",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "assumptions": {
            "one_sided_alpha_each_component": ALPHA,
            "independent_final_question_pairs_under_declared_sampling_model": True,
            "measurement_complete_and_candidate_already_frozen": True,
            "true_accuracy_gain": DESIGN_GAIN,
            "true_paired_discordance": DESIGN_DISCORDANCE,
            "extra_output_token_bound": EXTRA_COST_BOUND,
            "cost_variable": "Z=T_native-T_candidate; W=min(Z,1027); -1027<=W<=1027; W<=Z",
            "expected_capped_saving_at_least": DESIGN_CAPPED_SAVING,
            "cost_radius_formula": "1027*sqrt(2*log(20)/n)",
            "cost_power_lower_formula": "max(0,1-exp(-n*(100-radius)^2/(2*1027^2))) if 100>radius, else 0",
            "joint_power_lower_formula": "max(0,accuracy_power+cost_power_lower-1); no endpoint-independence assumption",
            "selection": "First n on prespecified 256-root-aligned grid with joint lower bound >=0.80",
            "scope_limit": "Conditional design power, not probability of finding a candidate or passing measurement; no universal finite-corpus or OOD guarantee",
        },
        "grid": rows,
        "selected": selected,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(design_report(), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.write_text(payload)
        print(f"Wrote deterministic precision calculation: {args.output}")


if __name__ == "__main__":
    main()
