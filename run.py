"""CLI runner for IFEval feedback experiments."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from tqdm import tqdm

import data
import llm
import methods
import metrics


def _parse_methods(methods_arg: str) -> list[str]:
    if methods_arg.strip().lower() == "all":
        return list(methods.ALL_METHODS)

    canonical_map = {m.lower(): m for m in methods.ALL_METHODS}
    chosen: list[str] = []
    for raw in methods_arg.split(","):
        token = raw.strip()
        if not token:
            continue
        key = token.lower()
        if key not in canonical_map:
            raise ValueError(
                f"Unknown method {token!r}. Valid choices: {', '.join(methods.ALL_METHODS)} or 'all'."
            )
        m = canonical_map[key]
        if m not in chosen:
            chosen.append(m)
    if not chosen:
        raise ValueError("No methods specified.")
    return chosen


def _load_existing_jsonl(path: str) -> dict[tuple[str, int, str, str], dict[str, Any]]:
    """Load saved raw records keyed by (method, key, provider, model)."""
    existing: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    if not os.path.exists(path):
        return existing
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sig = (
                rec["method"],
                int(rec["key"]),
                rec.get("provider", ""),
                rec.get("model", ""),
            )
            existing[sig] = rec
    return existing


def _save_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    order_idx = {m: i for i, m in enumerate(methods.ALL_METHODS)}
    sorted_records = sorted(
        records,
        key=lambda r: (
            r.get("provider", ""),
            r.get("model", ""),
            order_idx.get(r["method"], 999),
            int(r["key"]),
        ),
    )
    with open(path, "w", encoding="utf-8") as f:
        for rec in sorted_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IFEval feedback study methods.")
    parser.add_argument(
        "--methods",
        default="all",
        help="Comma-separated methods (B1,B2,B3,P-vague,P-names,P-full,L-full) or 'all'.",
    )
    parser.add_argument("--n", type=int, default=100, help="Number of IFEval prompts (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subset selection.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (method, prompt) pairs already saved in results/raw_responses.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write raw_responses.jsonl (default: results).",
    )
    args = parser.parse_args()

    selected_methods = _parse_methods(args.methods)
    provider_info = llm.get_provider_info()
    provider = provider_info["provider"]
    model = provider_info["model"]

    print(
        f"Provider: {provider} | Model: {model} | n={args.n} | seed={args.seed} | "
        f"Methods: {', '.join(selected_methods)}"
    )

    examples = data.load_ifeval_subset(n=args.n, seed=args.seed)
    raw_jsonl_path = os.path.join(args.output_dir, "raw_responses.jsonl")
    saved_map = _load_existing_jsonl(raw_jsonl_path)

    llm.reset_live_call_count()
    logical_calls_this_run = 0
    anomalies: list[str] = []

    total_tasks = len(selected_methods) * len(examples)
    pbar = tqdm(total=total_tasks, desc="Running IFEval", unit="item")

    records_by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in selected_methods}

    try:
        for method_name in selected_methods:
            for ex in examples:
                sig = (method_name, int(ex["key"]), provider, model)
                if args.resume and sig in saved_map:
                    rec = saved_map[sig]
                    records_by_method[method_name].append(rec)
                    for note in rec.get("anomalies", []):
                        anomalies.append(f"[{method_name} key={ex['key']}] {note}")
                    pbar.set_postfix(
                        method=method_name,
                        live_calls=llm.get_live_call_count(),
                        total_calls=logical_calls_this_run,
                    )
                    pbar.update(1)
                    continue

                rec = methods.run_method(method_name, ex)
                rec["provider"] = provider
                rec["model"] = model
                saved_map[sig] = rec
                records_by_method[method_name].append(rec)

                logical_calls_this_run += int(rec["num_llm_calls"])
                for note in rec.get("anomalies", []):
                    anomalies.append(f"[{method_name} key={ex['key']}] {note}")

                # Persist incrementally so --resume is always safe even after interruption.
                _save_jsonl(raw_jsonl_path, list(saved_map.values()))

                # Write a plain-text progress file readable any time.
                items_done = sum(len(v) for v in records_by_method.values())
                progress_path = os.path.join(args.output_dir, "progress.txt")
                with open(progress_path, "w", encoding="utf-8") as pf:
                    pf.write(
                        f"Progress: {items_done}/{total_tasks} items done\n"
                        f"Current method: {method_name}\n"
                        f"Live API calls: {llm.get_live_call_count()}\n"
                        f"Total logical calls: {logical_calls_this_run}\n"
                        f"Records saved: {len(saved_map)}\n"
                    )

                pbar.set_postfix(
                    method=method_name,
                    live_calls=llm.get_live_call_count(),
                    total_calls=logical_calls_this_run,
                )
                pbar.update(1)
    finally:
        pbar.close()

    _save_jsonl(raw_jsonl_path, list(saved_map.values()))

    print(f"\nSaved raw responses to: {raw_jsonl_path}")
    print(f"Live API calls made in this run: {llm.get_live_call_count()}")
    print(f"Total logical LLM calls across executed items: {logical_calls_this_run}")

    main_df = metrics.compute_main_table(records_by_method, selected_methods)
    if not main_df.empty:
        display_df = main_df[
            [
                "method",
                "variant",
                "n_prompts",
                "strict_prompt_acc",
                "loose_prompt_acc",
                "strict_inst_acc",
                "loose_inst_acc",
                "avg_calls",
                "avg_tokens",
            ]
        ].copy()
        for col in ["strict_prompt_acc", "loose_prompt_acc", "strict_inst_acc", "loose_inst_acc"]:
            display_df[col] = (display_df[col] * 100).map(lambda x: f"{x:.1f}%")
        display_df["avg_calls"] = display_df["avg_calls"].map(lambda x: f"{x:.2f}")
        display_df["avg_tokens"] = display_df["avg_tokens"].map(lambda x: f"{x:.0f}")
        print("\n=== Main Results Table ===")
        print(display_df.to_string(index=False))

    fix_break_df = metrics.compute_fix_break_table(records_by_method, selected_methods)
    if not fix_break_df.empty:
        print("\n=== Fix / Break Counts (Round 0 -> Final) ===")
        print(
            fix_break_df[
                [
                    "method",
                    "initial_pass",
                    "initial_fail",
                    "fixed_fail_to_pass",
                    "broken_pass_to_fail",
                    "net_gain",
                ]
            ].to_string(index=False)
        )

    if anomalies:
        print("\n=== Anomalies / Warnings ===")
        for a in anomalies:
            print(f"- {a}")
    else:
        print("\nNo anomalies detected.")


if __name__ == "__main__":
    main()
