"""Generate CSV tables, plots, example walkthroughs, and plain-language summary."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import llm
import methods
import metrics


def _load_records(
    raw_jsonl_path: str,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load saved raw records grouped by method."""
    if not os.path.exists(raw_jsonl_path):
        raise FileNotFoundError(
            f"Could not find {raw_jsonl_path}. Run run.py first to collect responses."
        )

    all_recs: list[dict[str, Any]] = []
    with open(raw_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_recs.append(json.loads(line))

    if not all_recs:
        raise RuntimeError(f"{raw_jsonl_path} is empty.")

    # Filter by provider/model if specified and matching records exist.
    if provider and model:
        filtered = [
            r for r in all_recs if r.get("provider") == provider and r.get("model") == model
        ]
        if filtered:
            all_recs = filtered

    by_method: dict[str, list[dict[str, Any]]] = {}
    for rec in all_recs:
        by_method.setdefault(rec["method"], []).append(rec)

    for m in by_method:
        by_method[m].sort(key=lambda r: int(r["key"]))
    return by_method


def _plot_cost_vs_accuracy(main_df: pd.DataFrame, out_path: str) -> None:
    """Plot average LLM calls vs strict prompt-level accuracy."""
    # Show non-oracle operational methods only (last-round / actual deployed result).
    plot_df = main_df[main_df["variant"] != "best_round_oracle"].copy()
    if plot_df.empty:
        return

    # Colour/marker by "Uses checker?" flag
    checker_color = "#1b9e77"   # green  — checker-assisted
    no_checker_color = "#d95f02"  # orange — no checker

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for _, row in plot_df.iterrows():
        uses_checker = bool(row["uses_checker"])
        marker = "D" if uses_checker else "o"
        color = checker_color if uses_checker else no_checker_color
        x = float(row["avg_calls"])
        y = float(row["strict_prompt_acc"]) * 100.0
        ax.scatter(x, y, s=110, marker=marker, color=color, edgecolors="black", zorder=3)
        ax.annotate(
            f"{row['method']}\n({x:.2f} calls, {y:.1f}%)",
            xy=(x, y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )

    # Legend for checker groups
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor=checker_color,
               markeredgecolor="black", markersize=9, label="checker-assisted"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=no_checker_color,
               markeredgecolor="black", markersize=9, label="no checker"),
    ]
    ax.legend(handles=legend_handles, title="Uses checker?", frameon=True, loc="lower right")

    ax.set_title("Cost vs. Accuracy (Strict Prompt-Level)", fontsize=13, pad=12)
    ax.set_xlabel("Average LLM Calls per Prompt (including critique & judge calls)", fontsize=11)
    ax.set_ylabel("Strict Prompt-Level Accuracy (%)", fontsize=11)
    ax.set_ylim(-5, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_accuracy_by_round(per_round_df: pd.DataFrame, out_path: str) -> None:
    """Plot strict prompt-level accuracy across refinement rounds 0..3."""
    if per_round_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for method_name, grp in per_round_df.groupby("method", sort=False):
        grp = grp.sort_values("round")
        ax.plot(
            grp["round"],
            grp["strict_prompt_acc"] * 100.0,
            marker="o",
            linewidth=2,
            label=method_name,
        )

    ax.set_title("Strict Prompt-Level Accuracy Across Refinement Rounds", fontsize=13, pad=12)
    ax.set_xlabel("Refinement Round (0 = shared initial draft)", fontsize=11)
    ax.set_ylabel("Strict Prompt-Level Accuracy (%)", fontsize=11)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(-5, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Method", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_per_type_heatmap(per_type_df: pd.DataFrame, out_path: str) -> None:
    """Plot strict instruction-type accuracy heatmap across methods."""
    if per_type_df.empty:
        return

    pivot = per_type_df.pivot(
        index="instruction_type", columns="method", values="strict_acc"
    )
    # Sort instruction types by average accuracy (hardest at the top).
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=True).index]

    preferred_cols = [
        c
        for c in ["B1", "B2", "B3 (checker)", "P-vague", "P-names", "P-full", "L-full"]
        if c in pivot.columns
    ]
    extra_cols = [c for c in pivot.columns if c not in preferred_cols]
    pivot = pivot[preferred_cols + extra_cols]

    fig_height = max(6.0, 0.42 * len(pivot))
    fig, ax = plt.subplots(figsize=(10, fig_height))
    sns.heatmap(
        pivot * 100.0,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Strict Accuracy (%)"},
        ax=ax,
    )
    ax.set_title("Strict Accuracy (%) by Instruction Type and Method", fontsize=13, pad=12)
    ax.set_xlabel("Method", fontsize=11)
    ax.set_ylabel("Instruction Type", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _truncate(text: str, max_chars: int = 700) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n... [truncated]"


def _write_examples_md(
    records_by_method: dict[str, list[dict[str, Any]]],
    out_path: str,
) -> None:
    """Write a few illustrative before/after examples from the actual run."""
    lines = [
        "# Example Before/After Responses\n",
        "Real examples from the run showing how refinement helped, failed, or broke constraints.\n",
    ]

    # Build quick lookup by key
    by_key: dict[int, dict[str, dict[str, Any]]] = {}
    for m, recs in records_by_method.items():
        for r in recs:
            by_key.setdefault(int(r["key"]), {})[m] = r

    selected: list[tuple[str, int, str]] = []

    # 1. Fixed example in P-full (Round 0 fail -> Final pass)
    for k, m_map in sorted(by_key.items()):
        if "P-full" in m_map:
            rec = m_map["P-full"]
            if not rec["per_round_checks"][0]["strict_follow_all"] and rec["final_check"]["strict_follow_all"]:
                selected.append(("Fixed by P-full (Round 0 Fail -> Final Pass)", k, "P-full"))
                break

    # 2. Broken example (pass -> fail on at least one rule) across any refinement method
    for m_name in ["P-full", "P-vague", "P-names", "L-full", "B2"]:
        found = False
        for k, m_map in sorted(by_key.items()):
            rec = m_map.get(m_name)
            if not rec:
                continue
            c0 = rec["per_round_checks"][0]["strict_follow_list"]
            cf = rec["final_check"]["strict_follow_list"]
            if any(p0 and not pf for p0, pf in zip(c0, cf)):
                selected.append((f"Regression / Broken Rule in {m_name} (pass -> fail)", k, m_name))
                found = True
                break
        if found:
            break

    # 3. Still failing after P-full (unfixable case)
    for k, m_map in sorted(by_key.items()):
        if "P-full" in m_map:
            rec = m_map["P-full"]
            if not rec["final_check"]["strict_follow_all"] and len(rec["per_round_responses"]) > 1:
                if not any(item[1] == k and item[2] == "P-full" for item in selected):
                    selected.append(("Remained Unfixed in P-full after Max Rounds", k, "P-full"))
                    break

    # 4. L-full example (if available and different key)
    for k, m_map in sorted(by_key.items()):
        if "L-full" in m_map:
            rec = m_map["L-full"]
            if len(rec["per_round_responses"]) > 1 and not any(item[1] == k for item in selected):
                selected.append(("LLM-Judge Refinement Example (L-full)", k, "L-full"))
                break

    if not selected:
        lines.append("_No multi-round examples available in the current dataset._\n")
    else:
        for idx, (title, key, m_name) in enumerate(selected, start=1):
            rec = by_key[key][m_name]
            c0 = rec["per_round_checks"][0]
            cf = rec["final_check"]
            r0 = rec["per_round_responses"][0]
            rf = rec["final_response"]
            rounds_used = len(rec["per_round_responses"]) - 1

            lines.append(f"## Example {idx}: {title} (Prompt key `{key}`, Method `{m_name}`)\n")
            lines.append(f"- **Rounds used:** {rounds_used} (stopped: `{rec.get('stopped_reason', '')}`)")
            lines.append(f"- **LLM calls:** {rec['num_llm_calls']} | **Tokens:** {rec['total_tokens']}")
            lines.append(f"- **Round 0 strict pass:** `{c0['strict_follow_all']}` -> {c0['strict_follow_list']}")
            lines.append(f"- **Final strict pass:** `{cf['strict_follow_all']}` -> {cf['strict_follow_list']}")
            lines.append("- **Constraints:**")
            for inst_id, desc, p0, pf in zip(
                c0["instruction_id_list"],
                c0["all_descriptions"],
                c0["strict_follow_list"],
                cf["strict_follow_list"],
            ):
                lines.append(
                    f"  - `{inst_id}` (Round 0: {'PASS' if p0 else 'FAIL'} -> Final: {'PASS' if pf else 'FAIL'}): {desc}"
                )
            lines.append("\n**Round 0 Response (excerpt):**\n")
            lines.append(f"```text\n{_truncate(r0)}\n```\n")
            lines.append("**Final Response (excerpt):**\n")
            lines.append(f"```text\n{_truncate(rf)}\n```\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_summary_md(
    main_df: pd.DataFrame,
    per_round_df: pd.DataFrame,
    per_type_df: pd.DataFrame,
    fix_break_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    out_path: str,
) -> None:
    """Write plain-language explanation of all tables and findings."""
    lines = [
        "# IFEval Feedback Study — Results Summary\n",
        "This file explains every output table and chart in plain language using the exact observed numbers.\n",
        "## 1. Main Results (`main_table.csv` & `cost_vs_accuracy.png`)\n",
        "- **What it shows:** Accuracy and cost for each method. *Prompt-level* means ALL rules in a prompt passed; *instruction-level* counts individual rules. *Strict* checks exact output; *loose* allows minor formatting wrappers (like removing a preamble line or markdown asterisks).",
        "- **Last-round vs. Oracle:** Standard rows use the method's actual final answer. Rows marked `(oracle)` pick the highest-scoring round or sample using the official checker (upper bound).\n",
    ]

    if not main_df.empty:
        for _, r in main_df.iterrows():
            checker_label = "checker-assisted" if r.get("uses_checker", False) else "no checker"
            lines.append(
                f"- **{r['method']}** ({r['variant']}, {checker_label}): "
                f"Strict prompt accuracy = **{r['strict_prompt_acc']*100:.1f}%** "
                f"(95% CI [{r['strict_prompt_ci_low']*100:.1f}%, {r['strict_prompt_ci_high']*100:.1f}%]), "
                f"Loose prompt = {r['loose_prompt_acc']*100:.1f}%, "
                f"Strict instruction = {r['strict_inst_acc']*100:.1f}%, "
                f"Avg calls = {r['avg_calls']:.2f}, Avg tokens = {r['avg_tokens']:.0f}."
            )

    lines.append("\n## 2. Accuracy by Round (`per_round.csv` & `accuracy_by_round.png`)\n")
    lines.append(
        "- **What it shows:** How strict prompt-level accuracy changes from Round 0 (shared initial answer) through Round 1, 2, and 3 (B2 runs 2 rounds; P-* and L-full run up to 3 rounds, carrying forward prompts that already passed and stopped early).\n"
    )
    if not per_round_df.empty:
        for m_name, grp in per_round_df.groupby("method", sort=False):
            pts = ", ".join(
                f"R{int(row['round'])}: {row['strict_prompt_acc']*100:.1f}%"
                for _, row in grp.sort_values("round").iterrows()
            )
            lines.append(f"- **{m_name}:** {pts}")

    lines.append("\n## 3. Fixed vs. Broken Rules (`fix_break.csv` — RQ3)\n")
    lines.append(
        "- **What it shows:** Comparing Round 0 against the final response across individual instructions: **fixed** (`fail -> pass`) vs. **broken** (`pass -> fail`, i.e., regressions introduced during rewriting).\n"
    )
    if not fix_break_df.empty:
        for _, r in fix_break_df.iterrows():
            lines.append(
                f"- **{r['method']}:** Fixed {int(r['fixed_fail_to_pass'])}/{int(r['initial_fail'])} "
                f"({r['fix_rate']*100:.1f}% of initial failures), "
                f"Broke {int(r['broken_pass_to_fail'])}/{int(r['initial_pass'])} "
                f"({r['break_rate']*100:.1f}% of initially passing rules), "
                f"Net gain = {int(r['net_gain']):+d} instructions."
            )

    lines.append("\n## 4. Instruction Types (`per_type.csv` & `per_type_heatmap.png` — RQ4)\n")
    lines.append(
        "- **What it shows:** Strict accuracy broken down by specific IFEval instruction ID (e.g. `length_constraints:number_words`).\n"
    )
    if not per_type_df.empty:
        target_method = "P-full" if "P-full" in per_type_df["method"].values else per_type_df["method"].iloc[0]
        sub = per_type_df[per_type_df["method"] == target_method].sort_values("strict_acc")
        hardest = sub.head(5)
        lines.append(f"- **Hardest instruction types under `{target_method}`:**")
        for _, r in hardest.iterrows():
            lines.append(
                f"  - `{r['instruction_type']}`: {r['strict_acc']*100:.1f}% "
                f"({int(r['strict_passed'])}/{int(r['count'])})"
            )

    lines.append("\n## 5. Statistical Significance (`significance.csv`)\n")
    lines.append(
        "- **What it shows:** Paired exact McNemar tests on prompt-level strict pass/fail. `a_only_pass` is prompts where Method A passed and Method B failed; `b_only_pass` is the reverse. A p-value below `0.05` indicates a statistically significant difference.\n"
    )
    if not sig_df.empty:
        for _, r in sig_df.iterrows():
            sig_label = "YES (p < 0.05)" if r["significant_0_05"] else "no"
            lines.append(
                f"- **{r['comparison']}:** {r['a_acc']*100:.1f}% vs {r['b_acc']*100:.1f}% "
                f"(diff {r['diff']*100:+.1f} pp, discordant {int(r['a_only_pass'])} vs {int(r['b_only_pass'])}, "
                f"p = {r['p_value']:.4f}, significant: {sig_label})."
            )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSV tables, plots, and summary from raw JSONL.")
    parser.add_argument(
        "--input",
        default=os.path.join("results", "raw_responses.jsonl"),
        help="Path to raw_responses.jsonl (default: results/raw_responses.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Output folder for tables and plots (default: results).",
    )
    args = parser.parse_args()

    provider_info = llm.get_provider_info()
    records_by_method = _load_records(
        args.input,
        provider=provider_info["provider"],
        model=provider_info["model"],
    )
    method_order = [m for m in methods.ALL_METHODS if m in records_by_method]

    os.makedirs(args.output_dir, exist_ok=True)

    main_df = metrics.compute_main_table(records_by_method, method_order)
    per_round_df = metrics.compute_per_round_table(records_by_method, method_order)
    per_type_df = metrics.compute_per_type_table(records_by_method, method_order)
    fix_break_df = metrics.compute_fix_break_table(records_by_method, method_order)
    sig_df = metrics.compute_significance_table(records_by_method)

    main_df.to_csv(os.path.join(args.output_dir, "main_table.csv"), index=False)
    per_round_df.to_csv(os.path.join(args.output_dir, "per_round.csv"), index=False)
    per_type_df.to_csv(os.path.join(args.output_dir, "per_type.csv"), index=False)
    fix_break_df.to_csv(os.path.join(args.output_dir, "fix_break.csv"), index=False)
    sig_df.to_csv(os.path.join(args.output_dir, "significance.csv"), index=False)

    _plot_cost_vs_accuracy(main_df, os.path.join(args.output_dir, "cost_vs_accuracy.png"))
    _plot_accuracy_by_round(per_round_df, os.path.join(args.output_dir, "accuracy_by_round.png"))
    _plot_per_type_heatmap(per_type_df, os.path.join(args.output_dir, "per_type_heatmap.png"))

    _write_examples_md(records_by_method, os.path.join(args.output_dir, "examples.md"))
    _write_summary_md(
        main_df,
        per_round_df,
        per_type_df,
        fix_break_df,
        sig_df,
        os.path.join(args.output_dir, "summary.md"),
    )

    print(f"Generated all tables, charts, examples.md, and summary.md in {args.output_dir}/")


if __name__ == "__main__":
    main()
