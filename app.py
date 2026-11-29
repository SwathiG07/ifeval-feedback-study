"""
app.py — Interactive Gradio demo for the IFEval Feedback Study.

Reuses existing functions from data.py, checker.py, methods.py, and llm.py
without modifying them. Supports instant cache replay from llm_cache.db
(default) or live local Ollama calls.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import gradio as gr
import pandas as pd

import checker
import data
import llm
import methods

# ---------------------------------------------------------------------------
# Constants & dataset loading
# ---------------------------------------------------------------------------
DEMO_METHODS = ["B1", "B2", "B3", "P-vague", "P-names", "P-full"]
RESULTS_DIR = "results"
MAIN_TABLE_PATH = os.path.join(RESULTS_DIR, "main_table_full.csv")
CHART_COST_ACC = os.path.join(RESULTS_DIR, "cost_vs_accuracy.png")
CHART_BY_ROUND = os.path.join(RESULTS_DIR, "accuracy_by_round.png")
CHART_HEATMAP = os.path.join(RESULTS_DIR, "per_type_heatmap.png")

_LLM_LOCK = threading.Lock()


class CacheMissError(RuntimeError):
    """Raised when Replay from cache is enabled and a prompt is not in llm_cache.db."""


# Load the exact 100 prompts used in the experiment (seed=42)
EXAMPLES: list[dict[str, Any]] = data.load_ifeval_subset(n=100, seed=42)
PROMPT_CHOICES: list[tuple[str, int]] = [
    (
        f"[{idx + 1}/100] key={ex['key']} | "
        f"{ex['prompt'][:75].replace(chr(10), ' ')}"
        f"{'...' if len(ex['prompt']) > 75 else ''}",
        idx,
    )
    for idx, ex in enumerate(EXAMPLES)
]


def _run_with_optional_replay(method_name: str, example: dict[str, Any], replay_only: bool) -> dict[str, Any]:
    """Call methods.run_method, blocking live API calls if replay_only is True."""
    with _LLM_LOCK:
        if not replay_only:
            return methods.run_method(method_name, example)

        orig_openai = llm._call_openai_compat
        orig_gemini = llm._call_gemini

        def _blocked_call(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise CacheMissError(
                "Cache miss while 'Replay from cache (no live calls)' is enabled. "
                "No live LLM call was made. Uncheck the box to query the local Ollama model live."
            )

        llm._call_openai_compat = _blocked_call
        llm._call_gemini = _blocked_call
        try:
            return methods.run_method(method_name, example)
        finally:
            llm._call_openai_compat = orig_openai
            llm._call_gemini = orig_gemini


def _format_run_output(example: dict[str, Any], res: dict[str, Any], method_name: str) -> str:
    """Format the prompt, per-round trace, feedback, and final summary as Markdown."""
    lines: list[str] = []

    # 1. Prompt and instruction list
    lines.append("## 1. Prompt & Instruction List\n")
    lines.append(f"**Prompt key:** `{example['key']}` | **Method:** `{method_name}`\n")
    lines.append(f"> {example['prompt']}\n")
    lines.append("**Instructions to satisfy:**")
    for idx, (inst_id, raw_kw) in enumerate(
        zip(example["instruction_id_list"], example["kwargs"]), start=1
    ):
        desc = checker.build_instruction_description(inst_id, raw_kw, prompt=example["prompt"])
        lines.append(f"{idx}. `{inst_id}` — {desc}")
    lines.append("")

    # 2. Per-round responses, pass/fail per instruction, and feedback
    lines.append("## 2. Round-by-Round Trace\n")
    per_round_resps = res.get("per_round_responses", [])
    per_round_chks = res.get("per_round_checks", [])
    feedback_hist = res.get("feedback_history", [])

    for r_idx, (resp_text, chk) in enumerate(zip(per_round_resps, per_round_chks)):
        if method_name == "B3":
            round_title = f"### Sample {r_idx + 1}"
        else:
            round_title = f"### Round {r_idx}" + (" (Initial Draft)" if r_idx == 0 else " (Refined)")
        overall = "PASS" if chk["strict_follow_all"] else "FAIL"
        lines.append(f"{round_title} — Strict Overall: **{overall}**\n")

        lines.append("**Per-instruction check:**")
        for inst_id, desc, passed in zip(
            chk["instruction_id_list"],
            chk["all_descriptions"],
            chk["strict_follow_list"],
        ):
            status = "✅ PASS" if passed else "❌ FAIL"
            lines.append(f"- {status} | `{inst_id}`: {desc}")

        lines.append("\n**Model response:**")
        lines.append(f"```text\n{resp_text.strip()}\n```")

        # Exact feedback sent back to the model (for P-methods)
        if r_idx < len(feedback_hist):
            lines.append(f"\n**Feedback sent to model after Round {r_idx}:**")
            lines.append(f"```text\n{feedback_hist[r_idx].strip()}\n```")
        lines.append("")

    # 3. Final response, strict pass/fail, calls and tokens
    final_chk = res["final_check"]
    final_status = "✅ PASS" if final_chk["strict_follow_all"] else "❌ FAIL"
    lines.append("## 3. Final Result & Cost Summary\n")
    lines.append(f"- **Final Strict Pass/Fail:** **{final_status}**")
    lines.append(f"- **Stopped Reason:** `{res.get('stopped_reason', '')}`")
    lines.append(
        f"- **LLM Calls:** `{res['num_llm_calls']}` "
        f"(live API calls this run: `{res.get('live_api_calls', 0)}`)"
    )
    lines.append(
        f"- **Tokens:** `{res['total_tokens']}` total "
        f"(`{res['prompt_tokens']}` prompt + `{res['completion_tokens']}` completion)"
    )
    lines.append("\n**Final Response:**")
    lines.append(f"```text\n{res['final_response'].strip()}\n```")

    return "\n".join(lines)


def run_demo(prompt_idx: int, method_name: str, replay_only: bool) -> str:
    """Gradio callback for the Run button."""
    if prompt_idx is None or not (0 <= int(prompt_idx) < len(EXAMPLES)):
        return "⚠️ Please select a valid prompt."
    example = EXAMPLES[int(prompt_idx)]
    try:
        res = _run_with_optional_replay(method_name, example, replay_only=bool(replay_only))
    except CacheMissError as exc:
        return (
            "## ⚠️ Cache Miss (Replay Mode Enabled)\n\n"
            f"{exc}\n\n"
            f"- **Prompt key:** `{example['key']}`\n"
            f"- **Method:** `{method_name}`"
        )
    except Exception as exc:
        return f"## ❌ Error\n\n`{type(exc).__name__}: {exc}`"

    return _format_run_output(example, res, method_name)


def _load_main_table() -> pd.DataFrame:
    if os.path.exists(MAIN_TABLE_PATH):
        return pd.read_csv(MAIN_TABLE_PATH)
    return pd.DataFrame({"info": [f"Missing {MAIN_TABLE_PATH}"]})


def build_app() -> gr.Blocks:
    """Construct the two-tab Gradio interface."""
    with gr.Blocks(title="IFEval Feedback Study Demo") as demo:
        gr.Markdown(
            "# IFEval Feedback Study — Interactive Demo\n"
            "Inspect how baseline and checker-assisted feedback methods refine LLM outputs "
            "on the 100-prompt `google/IFEval` experiment (`qwen2.5:7b`)."
        )

        with gr.Tab("Interactive Run"):
            with gr.Row():
                prompt_dd = gr.Dropdown(
                    choices=PROMPT_CHOICES,
                    value=0,
                    label="Select Experiment Prompt (100-prompt subset, seed=42)",
                    scale=3,
                )
                method_dd = gr.Dropdown(
                    choices=DEMO_METHODS,
                    value="P-full",
                    label="Method",
                    scale=1,
                )
            with gr.Row():
                replay_cb = gr.Checkbox(
                    value=True,
                    label="Replay from cache (no live calls)",
                )
                run_btn = gr.Button("Run", variant="primary")

            output_md = gr.Markdown(value="Click **Run** to inspect the selected prompt and method.")
            run_btn.click(
                fn=run_demo,
                inputs=[prompt_dd, method_dd, replay_cb],
                outputs=[output_md],
            )

        with gr.Tab("Results"):
            gr.Markdown("## Main Results (`results/main_table_full.csv`)")
            gr.Dataframe(value=_load_main_table(), interactive=False)

            gr.Markdown("## Charts")
            with gr.Row():
                if os.path.exists(CHART_COST_ACC):
                    gr.Image(value=CHART_COST_ACC, label="Cost vs. Accuracy", type="filepath")
                if os.path.exists(CHART_BY_ROUND):
                    gr.Image(value=CHART_BY_ROUND, label="Accuracy by Round", type="filepath")
            if os.path.exists(CHART_HEATMAP):
                gr.Image(value=CHART_HEATMAP, label="Per-Type Accuracy Heatmap", type="filepath")

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1")
