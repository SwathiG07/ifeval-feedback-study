"""
final_analysis.py — Report-ready analysis pass for the IFEval Feedback Study.

STRICT RULES (enforced in code):
- Makes ZERO new LLM calls.
- Reads only from results/raw_responses.jsonl and the IFEval dataset cache.
- Writes only to results/ and does not touch llm.py, methods.py, run.py,
  checker.py, data.py, or ifeval_checker/.

Implements Steps 2–8 from the analysis spec:
  Step 2: main_table_full.csv  (full metric table with token ratios)
  Step 3: significance_full.csv (all pairs, Holm-Bonferroni, bootstrap CI for diff)
  Step 4: per_type_full.csv    (per-type with n, low_sample flag, top-5 hardest)
  Step 5: fix_break_full.csv   (instruction + prompt level, raw counts)
  Step 6: pfull_failures.csv + pfull_failures.md
  Step 7: per_round_full.csv   (with n_still_refining)
  Step 8: report_facts.md      (all tables + verified statements)
"""

from __future__ import annotations

import collections
import itertools
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RAW_JSONL = os.path.join("results", "raw_responses.jsonl")
OUT_DIR = "results"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42

# Canonical method display order (non-oracle, last-round / actual deployed)
NON_ORACLE_METHODS = ["B1", "B2", "B3", "P-vague", "P-names", "P-full", "L-full"]

# Which methods use the IFEval program checker as a feedback signal?
USES_CHECKER: dict[str, bool] = {
    "B1": False,
    "B2": False,
    "B3": True,   # oracle best-of-3 uses checker to pick winner
    "P-vague": True,
    "P-names": True,
    "P-full": True,
    "L-full": False,
}

# Display labels for tables / charts
DISPLAY_LABEL: dict[str, str] = {
    "B1": "B1",
    "B2": "B2",
    "B3": "B3 (checker)",
    "P-vague": "P-vague",
    "P-names": "P-names",
    "P-full": "P-full",
    "L-full": "L-full",
}

REFINEMENT_METHODS = ["B2", "P-vague", "P-names", "P-full", "L-full"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_records() -> dict[str, list[dict[str, Any]]]:
    """Load raw_responses.jsonl and group by method (sorted by key)."""
    if not os.path.exists(RAW_JSONL):
        raise FileNotFoundError(f"Cannot find {RAW_JSONL}. Run run.py first.")
    recs: list[dict[str, Any]] = []
    with open(RAW_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    if not recs:
        raise RuntimeError(f"{RAW_JSONL} is empty.")
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_method.setdefault(r["method"], []).append(r)
    for m in by_method:
        by_method[m].sort(key=lambda r: int(r["key"]))
    return by_method


def load_prompts_by_key() -> dict[int, str]:
    """Load IFEval prompt text from local cache, keyed by row index."""
    cache_path = os.path.join(".hf_cache", "ifeval_train.jsonl")
    prompts: dict[int, str] = {}
    with open(cache_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                obj = json.loads(line)
                prompts[i] = obj.get("prompt", "")
    return prompts


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(values: list[int | bool], n_resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """95% percentile bootstrap CI for a binary list."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_diff_ci(a_vals: list[bool], b_vals: list[bool],
                      n_resamples: int = BOOTSTRAP_RESAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """95% bootstrap CI for paired accuracy difference (a - b)."""
    a_arr = np.asarray(a_vals, dtype=float)
    b_arr = np.asarray(b_vals, dtype=float)
    n = len(a_arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    diffs = a_arr[idx].mean(axis=1) - b_arr[idx].mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


# ---------------------------------------------------------------------------
# STEP 2: main_table_full.csv
# ---------------------------------------------------------------------------

def compute_main_table_full(by_method: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Full metric table: strict/loose prompt+instruction accuracy, CI, token ratios."""

    def score(recs: list[dict[str, Any]], check_key: str) -> dict[str, Any]:
        n = len(recs)
        s_prompt = [bool(r[check_key]["strict_follow_all"]) for r in recs]
        l_prompt = [bool(r[check_key]["loose_follow_all"]) for r in recs]
        s_inst_pass = sum(sum(r[check_key]["strict_follow_list"]) for r in recs)
        l_inst_pass = sum(sum(r[check_key]["loose_follow_list"]) for r in recs)
        inst_total = sum(len(r[check_key]["strict_follow_list"]) for r in recs)
        ci_low, ci_high = bootstrap_ci(s_prompt)
        avg_calls = sum(r["num_llm_calls"] for r in recs) / n
        avg_tokens = sum(r["total_tokens"] for r in recs) / n
        avg_prompt_tok = sum(r["prompt_tokens"] for r in recs) / n
        avg_comp_tok = sum(r["completion_tokens"] for r in recs) / n
        return dict(
            n_prompts=n,
            n_instructions=inst_total,
            strict_prompt_acc=sum(s_prompt) / n,
            strict_prompt_ci_low=ci_low,
            strict_prompt_ci_high=ci_high,
            loose_prompt_acc=sum(l_prompt) / n,
            strict_inst_acc=s_inst_pass / inst_total if inst_total else 0.0,
            loose_inst_acc=l_inst_pass / inst_total if inst_total else 0.0,
            avg_calls=avg_calls,
            avg_tokens=avg_tokens,
            avg_prompt_tokens=avg_prompt_tok,
            avg_completion_tokens=avg_comp_tok,
        )

    # Baseline token count (B1) for ratio column
    b1_tokens = (
        sum(r["total_tokens"] for r in by_method["B1"]) / len(by_method["B1"])
        if "B1" in by_method else 1.0
    )

    rows: list[dict[str, Any]] = []
    for method in NON_ORACLE_METHODS:
        recs = by_method.get(method, [])
        if not recs:
            continue
        check_key = "oracle_best_check" if method == "B3" else "final_check"
        s = score(recs, check_key)
        rows.append({
            "method": DISPLAY_LABEL[method],
            "uses_checker": USES_CHECKER[method],
            **s,
            "tokens_vs_b1": s["avg_tokens"] / b1_tokens if b1_tokens else float("nan"),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STEP 3: significance_full.csv (all pairs, Holm-Bonferroni)
# ---------------------------------------------------------------------------

HIGHLIGHTED_PAIRS = {
    ("P-full", "P-names"),
    ("P-names", "P-vague"),
    ("P-full", "P-vague"),
    ("P-full", "B3"),
    ("P-full", "B1"),
    ("B2", "B1"),
}


def compute_significance_full(by_method: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """All-pairs McNemar + Holm-Bonferroni + bootstrap CI for acc difference."""

    # Build key → pass map per method (use oracle_best_check for B3)
    key_pass: dict[str, dict[int, bool]] = {}
    for m, recs in by_method.items():
        ck = "oracle_best_check" if m == "B3" else "final_check"
        key_pass[m] = {int(r["key"]): bool(r[ck]["strict_follow_all"]) for r in recs}

    methods_present = [m for m in NON_ORACLE_METHODS if m in key_pass]
    pairs = list(itertools.combinations(methods_present, 2))

    rows: list[dict[str, Any]] = []
    for a_m, b_m in pairs:
        common = sorted(set(key_pass[a_m]) & set(key_pass[b_m]))
        if not common:
            continue
        a_pass = [key_pass[a_m][k] for k in common]
        b_pass = [key_pass[b_m][k] for k in common]
        n = len(common)

        both_pass = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
        a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
        b_only = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)
        both_fail = sum(1 for a, b in zip(a_pass, b_pass) if not a and not b)
        disc = a_only + b_only
        p_val = float(
            binomtest(k=a_only, n=disc, p=0.5, alternative="two-sided").pvalue
        ) if disc > 0 else 1.0

        diff_ci_low, diff_ci_high = bootstrap_diff_ci(a_pass, b_pass)
        label_a = DISPLAY_LABEL[a_m]
        label_b = DISPLAY_LABEL[b_m]
        highlighted = (
            (a_m, b_m) in HIGHLIGHTED_PAIRS or (b_m, a_m) in HIGHLIGHTED_PAIRS
        )

        rows.append({
            "method_a": label_a,
            "method_b": label_b,
            "n_paired": n,
            "acc_a": sum(a_pass) / n,
            "acc_b": sum(b_pass) / n,
            "diff_pp": (sum(a_pass) - sum(b_pass)) / n * 100,
            "only_a_correct": a_only,
            "only_b_correct": b_only,
            "both_correct": both_pass,
            "both_wrong": both_fail,
            "p_value": p_val,
            # placeholder; filled after Holm correction below
            "p_holm": float("nan"),
            "significant_at_0.05": False,
            "diff_ci_low_pp": diff_ci_low * 100,
            "diff_ci_high_pp": diff_ci_high * 100,
            "highlighted": highlighted,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Holm-Bonferroni correction
    p_vals = df["p_value"].values
    n_tests = len(p_vals)
    order = np.argsort(p_vals)
    p_holm = p_vals.copy()
    for rank, idx in enumerate(order):
        p_holm[idx] = min(1.0, p_vals[idx] * (n_tests - rank))
    # Enforce monotonicity (Holm is step-down)
    for rank in range(1, n_tests):
        idx = order[rank]
        prev_idx = order[rank - 1]
        p_holm[idx] = max(p_holm[idx], p_holm[prev_idx])
    df["p_holm"] = p_holm
    df["significant_at_0.05"] = df["p_holm"] < 0.05

    # Sort: highlighted first, then by p_value
    df = df.sort_values(["highlighted", "p_value"], ascending=[False, True]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# STEP 4: per_type_full.csv + 5 hardest types
# ---------------------------------------------------------------------------

def compute_per_type_full(by_method: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Per-type strict/loose accuracy with n and low_sample flag."""
    rows: list[dict[str, Any]] = []
    for method in NON_ORACLE_METHODS:
        recs = by_method.get(method, [])
        if not recs:
            continue
        ck = "oracle_best_check" if method == "B3" else "final_check"
        totals: collections.Counter[str] = collections.Counter()
        s_hits: collections.Counter[str] = collections.Counter()
        l_hits: collections.Counter[str] = collections.Counter()
        for rec in recs:
            chk = rec[ck]
            for iid, s_ok, l_ok in zip(
                chk["instruction_id_list"],
                chk["strict_follow_list"],
                chk["loose_follow_list"],
            ):
                totals[iid] += 1
                if s_ok:
                    s_hits[iid] += 1
                if l_ok:
                    l_hits[iid] += 1
        label = DISPLAY_LABEL[method]
        for iid in sorted(totals):
            n = totals[iid]
            rows.append({
                "method": label,
                "instruction_type": iid,
                "category": iid.split(":")[0],
                "n": n,
                "low_sample": n < 10,
                "strict_passed": s_hits[iid],
                "strict_acc": s_hits[iid] / n,
                "loose_passed": l_hits[iid],
                "loose_acc": l_hits[iid] / n,
            })
    return pd.DataFrame(rows)


def top5_hardest(per_type_df: pd.DataFrame, method: str = "P-full", min_n: int = 5) -> pd.DataFrame:
    """Return top-5 hardest instruction types for a method (n >= min_n)."""
    sub = per_type_df[(per_type_df["method"] == method) & (per_type_df["n"] >= min_n)]
    return sub.sort_values("strict_acc").head(5)[
        ["instruction_type", "n", "strict_passed", "strict_acc"]
    ].reset_index(drop=True)


# ---------------------------------------------------------------------------
# STEP 5: fix_break_full.csv (instruction + prompt level, raw counts)
# ---------------------------------------------------------------------------

def compute_fix_break_full(by_method: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Fix/break at both instruction level and prompt level."""
    rows: list[dict[str, Any]] = []
    for method in REFINEMENT_METHODS:
        recs = by_method.get(method, [])
        if not recs:
            continue

        # Instruction level
        inst_init_pass = inst_init_fail = inst_fixed = inst_broken = 0
        inst_stayed_pass = inst_stayed_fail = 0

        # Prompt level
        pmt_init_pass = pmt_init_fail = pmt_fixed = pmt_broken = 0
        pmt_stayed_pass = pmt_stayed_fail = 0

        for rec in recs:
            c0 = rec["per_round_checks"][0]
            cf = rec["final_check"]

            # Instruction level
            for p0, pf in zip(c0["strict_follow_list"], cf["strict_follow_list"]):
                if p0:
                    inst_init_pass += 1
                    if pf:
                        inst_stayed_pass += 1
                    else:
                        inst_broken += 1
                else:
                    inst_init_fail += 1
                    if pf:
                        inst_fixed += 1
                    else:
                        inst_stayed_fail += 1

            # Prompt level (all instructions must pass)
            p0_all = bool(c0["strict_follow_all"])
            pf_all = bool(cf["strict_follow_all"])
            if p0_all:
                pmt_init_pass += 1
                if pf_all:
                    pmt_stayed_pass += 1
                else:
                    pmt_broken += 1
            else:
                pmt_init_fail += 1
                if pf_all:
                    pmt_fixed += 1
                else:
                    pmt_stayed_fail += 1

        rows.append({
            "method": method,
            # Instruction-level counts
            "inst_total": inst_init_pass + inst_init_fail,
            "inst_initial_pass": inst_init_pass,
            "inst_initial_fail": inst_init_fail,
            "inst_fixed": inst_fixed,
            "inst_broken": inst_broken,
            "inst_stayed_pass": inst_stayed_pass,
            "inst_stayed_fail": inst_stayed_fail,
            "inst_fix_rate": inst_fixed / inst_init_fail if inst_init_fail else 0.0,
            "inst_break_rate": inst_broken / inst_init_pass if inst_init_pass else 0.0,
            "inst_net_gain": inst_fixed - inst_broken,
            # Prompt-level counts
            "pmt_total": pmt_init_pass + pmt_init_fail,
            "pmt_initial_pass": pmt_init_pass,
            "pmt_initial_fail": pmt_init_fail,
            "pmt_fixed": pmt_fixed,
            "pmt_broken": pmt_broken,
            "pmt_stayed_pass": pmt_stayed_pass,
            "pmt_stayed_fail": pmt_stayed_fail,
            "pmt_fix_rate": pmt_fixed / pmt_init_fail if pmt_init_fail else 0.0,
            "pmt_break_rate": pmt_broken / pmt_init_pass if pmt_init_pass else 0.0,
            "pmt_net_gain": pmt_fixed - pmt_broken,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STEP 6: P-full failures analysis
# ---------------------------------------------------------------------------

def _auto_label(rec: dict[str, Any]) -> str:
    """Classify a P-full failure prompt."""
    c0_list = rec["per_round_checks"][0]["strict_follow_list"]
    cf_list = rec["final_check"]["strict_follow_list"]
    # regressed: some instruction passed at some earlier round but failed at end
    for round_chk in rec["per_round_checks"][1:]:
        for r_pass, f_pass in zip(round_chk["strict_follow_list"], cf_list):
            if r_pass and not f_pass:
                return "regressed"
    # partially_fixed: at least one failing instruction was fixed
    if any(not p0 and pf for p0, pf in zip(c0_list, cf_list)):
        return "partially_fixed"
    return "never_fixed"


def compute_pfull_failures(
    by_method: dict[str, list[dict[str, Any]]],
    prompts_by_key: dict[int, str],
) -> tuple[pd.DataFrame, str]:
    """
    Returns (pfull_failures.csv DataFrame, pfull_failures.md string).
    """
    recs = by_method.get("P-full", [])
    fail_recs = [r for r in recs if not r["final_check"]["strict_follow_all"]]

    rows: list[dict[str, Any]] = []
    for rec in fail_recs:
        key = int(rec["key"])
        prompt_text = prompts_by_key.get(key, "")
        c0 = rec["per_round_checks"][0]
        cf = rec["final_check"]
        final_response = rec["final_response"]

        # Word count of final response
        word_count = len(final_response.split())

        # Per-round pass state (True/False per round per instruction)
        per_round_pass = []
        for chk in rec["per_round_checks"]:
            per_round_pass.append(chk["strict_follow_all"])
        rounds_used = len(rec["per_round_responses"]) - 1

        # Failed instruction types at round 0 and final
        failed_at_r0 = [
            iid for iid, ok in zip(c0["instruction_id_list"], c0["strict_follow_list"]) if not ok
        ]
        still_failed = [
            iid for iid, ok in zip(cf["instruction_id_list"], cf["strict_follow_list"]) if not ok
        ]

        label = _auto_label(rec)

        rows.append({
            "prompt_id": key,
            "prompt_text_200": prompt_text[:200],
            "failed_types_final": "; ".join(still_failed),
            "failed_types_r0": "; ".join(failed_at_r0),
            "per_round_pass_state": str(per_round_pass),
            "rounds_used": rounds_used,
            "final_word_count": word_count,
            "auto_label": label,
        })

    df = pd.DataFrame(rows)

    # --- Markdown for 5 example failures ---
    # Prefer one of each label type, then fill with any
    label_order = ["never_fixed", "partially_fixed", "regressed"]
    selected: list[dict[str, Any]] = []
    seen_keys: set[int] = set()
    for target_label in label_order:
        for rec in fail_recs:
            if int(rec["key"]) in seen_keys:
                continue
            if _auto_label(rec) == target_label:
                selected.append(rec)
                seen_keys.add(int(rec["key"]))
                break
        if len(selected) >= 5:
            break
    # Fill remaining slots
    for rec in fail_recs:
        if len(selected) >= 5:
            break
        if int(rec["key"]) not in seen_keys:
            selected.append(rec)
            seen_keys.add(int(rec["key"]))

    md_lines = [
        "# P-full Failures — Detailed Examples\n",
        "These are prompts where P-full's final response still failed strict checking.\n",
    ]

    # Count summary
    label_counts = df["auto_label"].value_counts().to_dict()
    md_lines.append("## Auto-label Summary\n")
    for lbl in ["never_fixed", "partially_fixed", "regressed"]:
        md_lines.append(f"- **{lbl}**: {label_counts.get(lbl, 0)} prompts")
    md_lines.append(f"- **Total P-full failures**: {len(df)} prompts\n")

    md_lines.append("## 5 Example Failures\n")
    for i, rec in enumerate(selected, 1):
        key = int(rec["key"])
        c0 = rec["per_round_checks"][0]
        cf = rec["final_check"]
        label = _auto_label(rec)
        prompt_text = prompts_by_key.get(key, "(prompt not found)")
        feedback_hist = rec.get("feedback_history", [])
        last_feedback = feedback_hist[-1] if feedback_hist else "(no feedback recorded)"
        final_resp = rec["final_response"][:600] + ("\n... [truncated]" if len(rec["final_response"]) > 600 else "")

        failed_types = [
            iid for iid, ok in zip(cf["instruction_id_list"], cf["strict_follow_list"]) if not ok
        ]

        md_lines.append(f"### Example {i} — Prompt key `{key}` ({label})\n")
        md_lines.append(f"**Instruction types that STILL failed:**")
        for iid in failed_types:
            # find description
            desc_idx = cf["instruction_id_list"].index(iid)
            desc = cf["all_descriptions"][desc_idx] if "all_descriptions" in cf else iid
            md_lines.append(f"  - `{iid}`: {desc}")
        md_lines.append(f"\n**Prompt text (first 200 chars):**")
        md_lines.append(f"> {prompt_text[:200]}")
        md_lines.append(f"\n**Last feedback given to model:**")
        md_lines.append(f"```\n{str(last_feedback)[:600]}\n```")
        md_lines.append(f"\n**Final response (first 600 chars):**")
        md_lines.append(f"```\n{final_resp}\n```\n")

    return df, "\n".join(md_lines) + "\n"


# ---------------------------------------------------------------------------
# STEP 7: per_round_full.csv
# ---------------------------------------------------------------------------

def compute_per_round_full(by_method: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Strict prompt-level accuracy per round with n_still_refining."""
    rows: list[dict[str, Any]] = []
    for method in REFINEMENT_METHODS:
        recs = by_method.get(method, [])
        if not recs:
            continue
        max_round = 2 if method == "B2" else 3
        n_prompts = len(recs)

        for r_idx in range(max_round + 1):
            round_checks = [
                rec["per_round_checks"][min(r_idx, len(rec["per_round_checks"]) - 1)]
                for rec in recs
            ]
            strict_p = sum(c["strict_follow_all"] for c in round_checks) / n_prompts
            loose_p = sum(c["loose_follow_all"] for c in round_checks) / n_prompts
            inst_tot = sum(len(c["strict_follow_list"]) for c in round_checks)
            strict_i = sum(sum(c["strict_follow_list"]) for c in round_checks) / inst_tot
            loose_i = sum(sum(c["loose_follow_list"]) for c in round_checks) / inst_tot

            # n_still_refining: prompts that have not yet passed at round r_idx
            # (i.e. still had work to do when entering round r_idx)
            if r_idx == 0:
                still_refining = n_prompts
            else:
                # Count prompts that had NOT already stopped (passed) before this round
                still_refining = sum(
                    1 for rec in recs
                    if not rec["per_round_checks"][min(r_idx - 1, len(rec["per_round_checks"]) - 1)]["strict_follow_all"]
                )

            rows.append({
                "method": method,
                "round": r_idx,
                "n_prompts_total": n_prompts,
                "n_still_refining": still_refining,
                "strict_prompt_acc": strict_p,
                "loose_prompt_acc": loose_p,
                "strict_inst_acc": strict_i,
                "loose_inst_acc": loose_i,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STEP 8: report_facts.md
# ---------------------------------------------------------------------------

def _fmt_tbl(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Render a DataFrame as a GitHub markdown table."""
    lines = []
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines.append(header)
    lines.append(sep)
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(format(v, float_fmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compute_report_facts(
    by_method: dict[str, list[dict[str, Any]]],
    main_full: pd.DataFrame,
    sig_full: pd.DataFrame,
    per_type_full: pd.DataFrame,
    fix_break_full: pd.DataFrame,
    per_round_full: pd.DataFrame,
    pfull_fail: pd.DataFrame,
) -> str:
    """Build report_facts.md: all tables + verified statements."""
    lines: list[str] = [
        "# report_facts.md — Verified Statements & All Tables\n",
        "_Generated by final_analysis.py from results/raw_responses.jsonl only._",
        "_No LLM calls were made in this analysis pass._\n",
    ]

    # --- Verified statements ---
    lines.append("## Verified Statements\n")

    # Count prompts and instruction types
    b1_recs = by_method.get("B1", [])
    n_prompts = len(b1_recs)
    all_iids: set[str] = set()
    for r in b1_recs:
        all_iids.update(r["final_check"]["instruction_id_list"])
    n_inst_types = len(all_iids)
    lines.append(f"- **Prompt count in 100-sample:** {n_prompts} prompts.")
    lines.append(f"- **Distinct instruction types in 100-sample:** {n_inst_types} types.")

    # Cheapest overall (non-oracle last-round, by avg_tokens)
    non_oracle_df = main_full.copy()
    if not non_oracle_df.empty:
        cheapest_tok = non_oracle_df.loc[non_oracle_df["avg_tokens"].idxmin()]
        cheapest_calls = non_oracle_df.loc[non_oracle_df["avg_calls"].idxmin()]
        lines.append(
            f"- **Cheapest method (tokens):** {cheapest_tok['method']} "
            f"({cheapest_tok['avg_tokens']:.1f} avg tokens)."
        )
        lines.append(
            f"- **Cheapest method (calls):** {cheapest_calls['method']} "
            f"({cheapest_calls['avg_calls']:.2f} avg calls)."
        )

        # Cheapest checker-assisted method (tokens)
        checker_df = non_oracle_df[non_oracle_df["uses_checker"] == True]
        if not checker_df.empty:
            cheapest_checker = checker_df.loc[checker_df["avg_tokens"].idxmin()]
            lines.append(
                f"- **Cheapest checker-assisted method (tokens):** {cheapest_checker['method']} "
                f"({cheapest_checker['avg_tokens']:.1f} avg tokens)."
            )

        # Token ratio: P-full vs B2 and vs B3
        pfull_row = non_oracle_df[non_oracle_df["method"] == "P-full"]
        b2_row = non_oracle_df[non_oracle_df["method"] == "B2"]
        b3_row = non_oracle_df[non_oracle_df["method"] == "B3 (checker)"]
        if not pfull_row.empty and not b2_row.empty:
            ratio_b2 = pfull_row["avg_tokens"].values[0] / b2_row["avg_tokens"].values[0]
            lines.append(
                f"- **Token ratio P-full / B2:** {ratio_b2:.3f} "
                f"(P-full uses {ratio_b2*100:.1f}% of B2's tokens)."
            )
        if not pfull_row.empty and not b3_row.empty:
            ratio_b3 = pfull_row["avg_tokens"].values[0] / b3_row["avg_tokens"].values[0]
            lines.append(
                f"- **Token ratio P-full / B3:** {ratio_b3:.3f} "
                f"(P-full uses {ratio_b3*100:.1f}% of B3's tokens)."
            )

    # Significance: P-full vs B3 after Holm
    if not sig_full.empty:
        def _sig_stmt(a_lbl: str, b_lbl: str) -> str:
            mask = (
                ((sig_full["method_a"] == a_lbl) & (sig_full["method_b"] == b_lbl)) |
                ((sig_full["method_a"] == b_lbl) & (sig_full["method_b"] == a_lbl))
            )
            row = sig_full[mask]
            if row.empty:
                return f"  - {a_lbl} vs {b_lbl}: NOT FOUND in significance table."
            r = row.iloc[0]
            sig = "SIGNIFICANT" if r["significant_at_0.05"] else "NOT significant"
            return (
                f"- **{a_lbl} vs {b_lbl} (Holm-corrected):** "
                f"p_raw={r['p_value']:.6f}, p_holm={r['p_holm']:.6f}, {sig} at α=0.05. "
                f"Diff = {r['diff_pp']:+.1f} pp (95% bootstrap CI: "
                f"{r['diff_ci_low_pp']:+.1f} to {r['diff_ci_high_pp']:+.1f} pp)."
            )

        lines.append(_sig_stmt("P-full", "B3 (checker)"))
        lines.append(_sig_stmt("P-names", "P-vague"))
        lines.append(_sig_stmt("P-full", "P-vague"))
        lines.append(_sig_stmt("P-full", "B1"))
        lines.append(_sig_stmt("B2", "B1"))

    # Fix/break for P-full at prompt level
    if not fix_break_full.empty:
        pf_fb = fix_break_full[fix_break_full["method"] == "P-full"]
        if not pf_fb.empty:
            r = pf_fb.iloc[0]
            lines.append(
                f"- **P-full fixed B1 prompt-level failures:** "
                f"{int(r['pmt_fixed'])} / {int(r['pmt_initial_fail'])} prompts "
                f"({r['pmt_fix_rate']*100:.1f}% fix rate)."
            )
            lines.append(
                f"- **P-full broke B1 prompt-level successes:** "
                f"{int(r['pmt_broken'])} / {int(r['pmt_initial_pass'])} prompts "
                f"({r['pmt_break_rate']*100:.1f}% break rate)."
            )

    # P-full failure label counts
    if not pfull_fail.empty:
        lc = pfull_fail["auto_label"].value_counts().to_dict()
        lines.append(
            f"- **P-full failure breakdown:** "
            f"never_fixed={lc.get('never_fixed', 0)}, "
            f"partially_fixed={lc.get('partially_fixed', 0)}, "
            f"regressed={lc.get('regressed', 0)}. "
            f"Total failing prompts={len(pfull_fail)}."
        )

    lines.append("")

    # --- All tables ---
    lines.append("## Table 1: Main Results (non-oracle, last-round)\n")
    lines.append(_fmt_tbl(main_full.round(4)))

    lines.append("\n## Table 2: Significance Tests (all pairs, Holm-Bonferroni corrected)\n")
    sig_display = sig_full[[
        "method_a", "method_b", "acc_a", "acc_b", "diff_pp",
        "only_a_correct", "only_b_correct",
        "p_value", "p_holm", "significant_at_0.05",
        "diff_ci_low_pp", "diff_ci_high_pp", "highlighted"
    ]].copy()
    lines.append(_fmt_tbl(sig_display.round(4)))

    lines.append("\n## Table 3: Fix/Break (instruction + prompt level)\n")
    lines.append(_fmt_tbl(fix_break_full.round(4)))

    lines.append("\n## Table 4: Per-Round Accuracy\n")
    lines.append(_fmt_tbl(per_round_full.round(4)))

    lines.append("\n## Table 5: Top-5 Hardest Instruction Types (P-full, n≥5)\n")
    hardest = top5_hardest(per_type_full)
    lines.append(_fmt_tbl(hardest.round(4)))

    lines.append("\n## Table 6: P-full Failure Label Summary\n")
    if not pfull_fail.empty:
        lbl_summary = pfull_fail["auto_label"].value_counts().reset_index()
        lbl_summary.columns = ["auto_label", "count"]
        lines.append(_fmt_tbl(lbl_summary))

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("final_analysis.py — Analysis-only pass (zero LLM calls)")
    print("=" * 60)

    os.makedirs(OUT_DIR, exist_ok=True)

    print("\n[1/8] Loading records from", RAW_JSONL)
    by_method = load_records()
    for m, recs in by_method.items():
        print(f"  {m}: {len(recs)} records")

    print("\n[2/8] Loading prompt texts from .hf_cache/")
    prompts_by_key = load_prompts_by_key()
    print(f"  Loaded {len(prompts_by_key)} prompts")

    # ---- Step 2: main_table_full.csv ----
    print("\n[3/8] Computing main_table_full.csv ...")
    main_full = compute_main_table_full(by_method)

    # Cross-check against existing main_table.csv
    existing_path = os.path.join(OUT_DIR, "main_table.csv")
    if os.path.exists(existing_path):
        existing = pd.read_csv(existing_path)
        # Compare strict_prompt_acc for non-oracle last-round methods
        LABEL_MAP = {
            "B1": "B1", "B2": "B2", "B3 (oracle)": "B3 (checker)",
            "P-vague": "P-vague", "P-names": "P-names", "P-full": "P-full", "L-full": "L-full",
        }
        discrepancies = []
        for _, row in existing.iterrows():
            if row.get("variant") in ("last_round", "single_shot", "oracle_best_of_3"):
                lbl = LABEL_MAP.get(row["method"])
                if lbl is None:
                    continue
                new_row = main_full[main_full["method"] == lbl]
                if new_row.empty:
                    continue
                old_acc = round(float(row["strict_prompt_acc"]), 4)
                new_acc = round(float(new_row["strict_prompt_acc"].values[0]), 4)
                if abs(old_acc - new_acc) > 0.001:
                    discrepancies.append(
                        f"  DISCREPANCY: {lbl}: old={old_acc:.4f} new={new_acc:.4f}"
                    )
        if discrepancies:
            print("⚠️  DISCREPANCIES vs existing main_table.csv:")
            for d in discrepancies:
                print(d)
            print("STOPPING as instructed. Fix discrepancies before proceeding.")
            return
        else:
            print("  ✅ All strict_prompt_acc values match existing main_table.csv")

    main_full.to_csv(os.path.join(OUT_DIR, "main_table_full.csv"), index=False)
    print(f"  Wrote main_table_full.csv ({len(main_full)} rows)")

    # ---- Step 3: significance_full.csv ----
    print("\n[4/8] Computing significance_full.csv (all pairs, Holm-Bonferroni) ...")
    sig_full = compute_significance_full(by_method)
    sig_full.to_csv(os.path.join(OUT_DIR, "significance_full.csv"), index=False)
    print(f"  Wrote significance_full.csv ({len(sig_full)} pairs)")

    # ---- Step 4: per_type_full.csv ----
    print("\n[5/8] Computing per_type_full.csv ...")
    per_type_full = compute_per_type_full(by_method)
    per_type_full.to_csv(os.path.join(OUT_DIR, "per_type_full.csv"), index=False)
    hardest = top5_hardest(per_type_full)
    print(f"  Wrote per_type_full.csv ({len(per_type_full)} rows)")
    print("  Top-5 hardest types (P-full, n>=5):")
    for _, r in hardest.iterrows():
        print(f"    {r['instruction_type']}: {r['strict_acc']*100:.1f}% (n={int(r['n'])})")

    # ---- Step 5: fix_break_full.csv ----
    print("\n[6/8] Computing fix_break_full.csv ...")
    fix_break_full = compute_fix_break_full(by_method)
    fix_break_full.to_csv(os.path.join(OUT_DIR, "fix_break_full.csv"), index=False)
    print(f"  Wrote fix_break_full.csv ({len(fix_break_full)} rows)")

    # ---- Step 6: P-full failures ----
    print("\n[7/8] Computing P-full failure analysis ...")
    pfull_fail, pfull_md = compute_pfull_failures(by_method, prompts_by_key)
    pfull_fail.to_csv(os.path.join(OUT_DIR, "pfull_failures.csv"), index=False)
    with open(os.path.join(OUT_DIR, "pfull_failures.md"), "w", encoding="utf-8") as f:
        f.write(pfull_md)
    print(f"  Wrote pfull_failures.csv ({len(pfull_fail)} failing prompts)")
    label_counts = pfull_fail["auto_label"].value_counts().to_dict()
    print(f"  Label counts: {label_counts}")

    # ---- Step 7: per_round_full.csv ----
    print("\n[8/8] Computing per_round_full.csv ...")
    per_round_full = compute_per_round_full(by_method)
    per_round_full.to_csv(os.path.join(OUT_DIR, "per_round_full.csv"), index=False)
    print(f"  Wrote per_round_full.csv ({len(per_round_full)} rows)")

    # ---- Step 8: report_facts.md ----
    print("\n[9/9] Writing report_facts.md ...")
    facts_md = compute_report_facts(
        by_method, main_full, sig_full, per_type_full,
        fix_break_full, per_round_full, pfull_fail,
    )
    with open(os.path.join(OUT_DIR, "report_facts.md"), "w", encoding="utf-8") as f:
        f.write(facts_md)
    print("  Wrote report_facts.md")

    # ---- Final file listing ----
    print("\n" + "=" * 60)
    print("ALL OUTPUT FILES IN results/:")
    print("=" * 60)
    for fname in sorted(os.listdir(OUT_DIR)):
        fpath = os.path.join(OUT_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {fname:<40} {size_kb:8.1f} KB")

    # Print verified statements section from report_facts.md
    print("\n" + "=" * 60)
    print("VERIFIED STATEMENTS:")
    print("=" * 60)
    in_stmts = False
    for line in facts_md.splitlines():
        if line.startswith("## Verified Statements"):
            in_stmts = True
            continue
        if in_stmts and line.startswith("## "):
            break
        if in_stmts and line.strip():
            print(line)

    print("\n✅ final_analysis.py complete — zero LLM calls made.")


if __name__ == "__main__":
    main()
