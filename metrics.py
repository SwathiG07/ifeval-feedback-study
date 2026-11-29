"""Official IFEval metrics, per-round curves, fix/break counts, and statistics."""

from __future__ import annotations

import collections
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REFINEMENT_METHODS = ["B2", "P-vague", "P-names", "P-full", "L-full"]

# Which methods use the IFEval checker as feedback signal?
# B1 — single-shot (no checker feedback); B2 — self-refine (no checker);
# B3 — oracle best-of-3 (checker picks winner); P-* — checker-assisted;
# L-full — LLM-judge only (no checker feedback)
USES_CHECKER: dict[str, bool] = {
    "B1": False,
    "B2": False,
    "B3": True,   # oracle best-of-3 uses checker to select best sample
    "P-vague": True,
    "P-names": True,
    "P-full": True,
    "L-full": False,
}


def _bootstrap_ci(
    values: list[int | bool],
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for a binary accuracy list."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _score_records_variant(
    records: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    """Compute aggregate accuracy and cost metrics for one method's records.

    variant:
        "last" -> uses final_check (actual final response)
        "oracle" -> uses oracle_best_check (best-round or best-of-3 chosen by checker)
    """
    check_key = "oracle_best_check" if variant == "oracle" else "final_check"
    n_prompts = len(records)
    strict_prompt_list = [bool(r[check_key]["strict_follow_all"]) for r in records]
    loose_prompt_list = [bool(r[check_key]["loose_follow_all"]) for r in records]

    strict_inst_pass = sum(sum(r[check_key]["strict_follow_list"]) for r in records)
    loose_inst_pass = sum(sum(r[check_key]["loose_follow_list"]) for r in records)
    inst_total = sum(len(r[check_key]["strict_follow_list"]) for r in records)

    strict_prompt_acc = sum(strict_prompt_list) / n_prompts if n_prompts else 0.0
    loose_prompt_acc = sum(loose_prompt_list) / n_prompts if n_prompts else 0.0
    strict_inst_acc = strict_inst_pass / inst_total if inst_total else 0.0
    loose_inst_acc = loose_inst_pass / inst_total if inst_total else 0.0

    ci_low, ci_high = _bootstrap_ci(strict_prompt_list, n_resamples=10000, seed=42)

    avg_calls = sum(r["num_llm_calls"] for r in records) / n_prompts if n_prompts else 0.0
    avg_tokens = sum(r["total_tokens"] for r in records) / n_prompts if n_prompts else 0.0
    avg_prompt_tokens = sum(r["prompt_tokens"] for r in records) / n_prompts if n_prompts else 0.0
    avg_comp_tokens = sum(r["completion_tokens"] for r in records) / n_prompts if n_prompts else 0.0
    any_estimated = any(r.get("any_tokens_estimated", False) for r in records)

    return {
        "n_prompts": n_prompts,
        "n_instructions": inst_total,
        "strict_prompt_acc": strict_prompt_acc,
        "strict_prompt_ci_low": ci_low,
        "strict_prompt_ci_high": ci_high,
        "loose_prompt_acc": loose_prompt_acc,
        "strict_inst_acc": strict_inst_acc,
        "loose_inst_acc": loose_inst_acc,
        "avg_calls": avg_calls,
        "avg_tokens": avg_tokens,
        "avg_prompt_tokens": avg_prompt_tokens,
        "avg_completion_tokens": avg_comp_tokens,
        "any_tokens_estimated": any_estimated,
    }


def compute_main_table(
    records_by_method: dict[str, list[dict[str, Any]]],
    method_order: list[str],
) -> pd.DataFrame:
    """Build main_table.csv including last-round and oracle best-round variants."""
    rows: list[dict[str, Any]] = []
    for method in method_order:
        recs = records_by_method.get(method, [])
        if not recs:
            continue

        if method == "B1":
            stats = _score_records_variant(recs, variant="last")
            rows.append(
                {
                    "method": "B1",
                    "variant": "single_shot",
                    "uses_checker": USES_CHECKER.get("B1", False),
                    **stats,
                }
            )
        elif method == "B3":
            stats = _score_records_variant(recs, variant="oracle")
            rows.append(
                {
                    "method": "B3 (checker)",
                    "variant": "oracle_best_of_3",
                    "uses_checker": USES_CHECKER.get("B3", True),
                    **stats,
                }
            )
        else:
            last_stats = _score_records_variant(recs, variant="last")
            rows.append(
                {
                    "method": method,
                    "variant": "last_round",
                    "uses_checker": USES_CHECKER.get(method, False),
                    **last_stats,
                }
            )
            oracle_stats = _score_records_variant(recs, variant="oracle")
            rows.append(
                {
                    "method": f"{method} (oracle)",
                    "variant": "best_round_oracle",
                    "uses_checker": USES_CHECKER.get(method, False),
                    **oracle_stats,
                }
            )

    return pd.DataFrame(rows)


def compute_per_round_table(
    records_by_method: dict[str, list[dict[str, Any]]],
    method_order: list[str],
) -> pd.DataFrame:
    """Compute accuracy after round 0, 1, 2, 3 for each refinement method."""
    rows: list[dict[str, Any]] = []
    for method in method_order:
        if method not in REFINEMENT_METHODS:
            continue
        recs = records_by_method.get(method, [])
        if not recs:
            continue

        max_round = 2 if method == "B2" else 3
        n_prompts = len(recs)

        for r_idx in range(max_round + 1):
            # If a method stopped early (e.g. passed at round 0 or 1), carry forward its final state.
            round_checks = [
                rec["per_round_checks"][min(r_idx, len(rec["per_round_checks"]) - 1)]
                for rec in recs
            ]
            strict_p = sum(c["strict_follow_all"] for c in round_checks) / n_prompts
            loose_p = sum(c["loose_follow_all"] for c in round_checks) / n_prompts
            inst_tot = sum(len(c["strict_follow_list"]) for c in round_checks)
            strict_i = sum(sum(c["strict_follow_list"]) for c in round_checks) / inst_tot
            loose_i = sum(sum(c["loose_follow_list"]) for c in round_checks) / inst_tot

            rows.append(
                {
                    "method": method,
                    "round": r_idx,
                    "n_prompts": n_prompts,
                    "strict_prompt_acc": strict_p,
                    "loose_prompt_acc": loose_p,
                    "strict_inst_acc": strict_i,
                    "loose_inst_acc": loose_i,
                }
            )

    return pd.DataFrame(rows)


def compute_per_type_table(
    records_by_method: dict[str, list[dict[str, Any]]],
    method_order: list[str],
) -> pd.DataFrame:
    """Compute strict and loose accuracy per instruction type ID for every method."""
    rows: list[dict[str, Any]] = []
    for method in method_order:
        recs = records_by_method.get(method, [])
        if not recs:
            continue

        totals = collections.Counter()
        strict_hits = collections.Counter()
        loose_hits = collections.Counter()

        for rec in recs:
            chk = rec["final_check"]
            for inst_id, s_ok, l_ok in zip(
                chk["instruction_id_list"],
                chk["strict_follow_list"],
                chk["loose_follow_list"],
            ):
                totals[inst_id] += 1
                if s_ok:
                    strict_hits[inst_id] += 1
                if l_ok:
                    loose_hits[inst_id] += 1

        label = "B3 (oracle)" if method == "B3" else method
        for inst_id in sorted(totals.keys()):
            tot = totals[inst_id]
            rows.append(
                {
                    "method": label,
                    "instruction_type": inst_id,
                    "category": inst_id.split(":")[0],
                    "count": tot,
                    "strict_passed": strict_hits[inst_id],
                    "strict_acc": strict_hits[inst_id] / tot,
                    "loose_passed": loose_hits[inst_id],
                    "loose_acc": loose_hits[inst_id] / tot,
                }
            )

    return pd.DataFrame(rows)


def compute_fix_break_table(
    records_by_method: dict[str, list[dict[str, Any]]],
    method_order: list[str],
) -> pd.DataFrame:
    """Compute Round 0 -> Final fixed (fail->pass) and broken (pass->fail) counts."""
    rows: list[dict[str, Any]] = []
    for method in method_order:
        if method not in REFINEMENT_METHODS:
            continue
        recs = records_by_method.get(method, [])
        if not recs:
            continue

        init_pass = 0
        init_fail = 0
        fixed = 0
        broken = 0
        stayed_pass = 0
        stayed_fail = 0

        for rec in recs:
            c0 = rec["per_round_checks"][0]["strict_follow_list"]
            cf = rec["final_check"]["strict_follow_list"]
            for p0, pf in zip(c0, cf):
                if p0:
                    init_pass += 1
                    if pf:
                        stayed_pass += 1
                    else:
                        broken += 1
                else:
                    init_fail += 1
                    if pf:
                        fixed += 1
                    else:
                        stayed_fail += 1

        total_inst = init_pass + init_fail
        rows.append(
            {
                "method": method,
                "total_instructions": total_inst,
                "initial_pass": init_pass,
                "initial_fail": init_fail,
                "fixed_fail_to_pass": fixed,
                "broken_pass_to_fail": broken,
                "stayed_pass": stayed_pass,
                "stayed_fail": stayed_fail,
                "fix_rate": (fixed / init_fail) if init_fail else 0.0,
                "break_rate": (broken / init_pass) if init_pass else 0.0,
                "net_gain": fixed - broken,
            }
        )

    return pd.DataFrame(rows)


def _exact_mcnemar(a_pass: list[bool], b_pass: list[bool]) -> dict[str, Any]:
    """Run exact two-sided McNemar test on paired boolean prompt outcomes."""
    both_pass = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)
    both_fail = sum(1 for a, b in zip(a_pass, b_pass) if not a and not b)
    n_discordant = a_only + b_only
    if n_discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(k=a_only, n=n_discordant, p=0.5, alternative="two-sided").pvalue)
    n = len(a_pass)
    return {
        "n_paired": n,
        "a_acc": (sum(a_pass) / n) if n else 0.0,
        "b_acc": (sum(b_pass) / n) if n else 0.0,
        "diff": ((sum(a_pass) - sum(b_pass)) / n) if n else 0.0,
        "both_pass": both_pass,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "both_fail": both_fail,
        "p_value": p_val,
        "significant_0_05": p_val < 0.05,
    }


def compute_significance_table(
    records_by_method: dict[str, list[dict[str, Any]]],
) -> pd.DataFrame:
    """Run paired McNemar tests (prompt-level strict) for all requested pairs."""
    pairs = [
        ("B2", "B1"),
        ("B3", "B1"),
        ("P-vague", "B1"),
        ("P-names", "B1"),
        ("P-full", "B1"),
        ("L-full", "B1"),
        ("P-full", "P-vague"),
        ("P-full", "L-full"),
        ("P-full", "B3"),
    ]

    # Map key -> strict_follow_all per method
    key_map: dict[str, dict[int, bool]] = {}
    for m, recs in records_by_method.items():
        key_map[m] = {r["key"]: bool(r["final_check"]["strict_follow_all"]) for r in recs}

    rows: list[dict[str, Any]] = []
    for a_name, b_name in pairs:
        if a_name not in key_map or b_name not in key_map:
            continue
        common_keys = sorted(set(key_map[a_name].keys()) & set(key_map[b_name].keys()))
        if not common_keys:
            continue
        a_pass = [key_map[a_name][k] for k in common_keys]
        b_pass = [key_map[b_name][k] for k in common_keys]
        res = _exact_mcnemar(a_pass, b_pass)
        label_a = "B3 (checker)" if a_name == "B3" else a_name
        label_b = "B3 (checker)" if b_name == "B3" else b_name
        rows.append(
            {
                "comparison": f"{label_a} vs {label_b}",
                "method_a": label_a,
                "method_b": label_b,
                **res,
            }
        )

    return pd.DataFrame(rows)
