# IFEval Feedback Study

A beginner-friendly, reproducible Python experiment comparing how different kinds of feedback help an LLM satisfy verifiable constraints on the **IFEval** benchmark (`google/IFEval`).

## Research Questions

- **RQ1:** Does checker (program) feedback beat the model's own critique at similar cost?
- **RQ2:** Does feedback detail matter (`P-vague` vs `P-names` vs `P-full`)?
- **RQ3:** How often does refinement break rules that were already satisfied?
- **RQ4:** Which instruction types stay unfixable?

## Project Structure

- `llm.py` — Single `llm(prompt, temperature)` wrapper supporting Gemini (`google-genai`) and OpenAI-compatible endpoints (Groq, Ollama, etc.), with disk SQLite caching, token counting, exponential backoff, and sleep between calls.
- `data.py` — Loads `google/IFEval` from Hugging Face and samples a deterministic subset (`seed=42`).
- `checker.py` — Clean wrapper around the vendored official Google Research IFEval checker.
- `ifeval_checker/` — Vendored official `instruction_following_eval` verification code.
- `methods.py` — Experimental methods (`B1`, `B2`, `B3`, `P-vague`, `P-names`, `P-full`, `L-full`).
- `metrics.py` — Official strict/loose scoring, per-round accuracy, fix/break counts, McNemar tests, and bootstrap confidence intervals.
- `run.py` — Main CLI to run experiments and save raw JSONL responses.
- `make_report_assets.py` — Generates CSV tables, plots, example responses, and `results/summary.md`.
- `stage1_verify.py` — Stage 1 verification script (tests the checker on 3 hand-written responses and verifies cache/wrapper behavior).

## Setup (Step-by-Step for Beginners)

### 1. Create and activate the virtual environment

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install required packages

```bash
pip install -r requirements.txt
```

### 3. Download NLTK tokenizer data (one-time)

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 4. Configure your API key in `.env`

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Open `.env` in any text editor and fill in your credentials:

- **Option A: Google Gemini**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=your-actual-key-here
  GEMINI_MODEL=gemini-2.5-flash
  ```

- **Option B: Groq / OpenAI-compatible / Local Ollama**
  ```env
  LLM_PROVIDER=openai_compat
  LLM_BASE_URL=https://api.groq.com/openai/v1
  LLM_API_KEY=your-actual-key-here
  LLM_MODEL=llama-3.3-70b-versatile
  ```

> Never commit `.env` to Git (it is already listed in `.gitignore`).

## Running the Project

### Verify the checker and cache (no API calls needed)

```bash
python stage1_verify.py
```

### Smoke test (10 prompts)

```bash
python run.py --methods all --n 10 --resume
```

### Full experiment (100 prompts)

```bash
python run.py --methods all --n 100 --resume
```

### Regenerate all tables, charts, and summary from saved results / cache

```bash
python make_report_assets.py
```

All outputs are written to the `results/` folder.


## Reproduce the Final Results

With `venv` activated, `requirements.lock.txt` installed, and `results/raw_responses.jsonl` + `llm_cache.db` present:

```powershell
# 1. Run the full 100-prompt experiment (uses llm_cache.db / --resume if already completed)
.\venv\Scripts\python.exe run.py --methods all --n 100 --resume

# 2. Regenerate base tables, charts, examples.md, and summary.md
.\venv\Scripts\python.exe make_report_assets.py

# 3. Run the report-ready analysis pass (zero LLM calls)
.\venv\Scripts\python.exe final_analysis.py

# 4. Run the read-only consistency check (zero LLM calls)
.\venv\Scripts\python.exe check_consistency.py
```

## Files in `results/`

- `raw_responses.jsonl` — Raw per-prompt, per-method responses, per-round checks, and token counts for all 700 runs (7 methods × 100 prompts).
- `main_table.csv` — Base summary table of strict/loose accuracy, bootstrap CIs, calls, and tokens (including oracle variants).
- `main_table_full.csv` — Final non-oracle summary table with 10,000-resample bootstrap CIs, token ratios vs. B1, and `uses_checker`.
- `per_round.csv` — Strict and loose accuracy across rounds 0–3 for refinement methods.
- `per_round_full.csv` — Per-round accuracy table including `n_still_refining` at each round.
- `per_type.csv` — Base strict and loose accuracy broken down by IFEval instruction type and method.
- `per_type_full.csv` — Per-type accuracy table with sample counts (`n`) and a `low_sample` (`n < 10`) flag.
- `fix_break.csv` — Base instruction-level Round 0 -> Final fix/break counts and rates.
- `fix_break_full.csv` — Raw fix/break counts and rates at both instruction level and prompt level.
- `significance.csv` — Base exact McNemar test results for key method comparisons against B1/P-full.
- `significance_full.csv` — All-pairs exact McNemar tests (21 pairs) with Holm-Bonferroni `p_holm` and paired bootstrap difference CIs.
- `pfull_failures.csv` — All 9 prompts where P-full's final response still failed strict checking, with auto-labels (`never_fixed`, `partially_fixed`, `regressed`).
- `pfull_failures.md` — Detailed walkthrough of 5 failing P-full prompts showing instruction text, feedback, and truncated final response.
- `cost_vs_accuracy.png` — Scatter plot of average LLM calls vs. strict prompt-level accuracy (`checker-assisted` vs. `no checker`).
- `accuracy_by_round.png` — Line chart of strict prompt-level accuracy across refinement rounds 0–3.
- `per_type_heatmap.png` — Heatmap of strict accuracy (%) across instruction types and methods.
- `examples.md` — Illustrative before/after responses showing fixes, regressions, and unfixable cases.
- `summary.md` — Plain-language summary of all base tables and charts.
- `report_facts.md` — Single reference markdown file containing all final tables and computed verified statements.
- `consistency_check.md` — Read-only reconciliation report for `nth_paragraph_first_word` counts and `regressed` vs. `broken` definitions.
- `run_metadata.json` — Reproducibility metadata (model, Ollama version, method temperatures/rounds, dataset size/seed, Python/OS).
- `progress.txt` — Leftover progress status snapshot written during `run.py` execution.

## Run the Demo

Launch the interactive Gradio demo (replays from `llm_cache.db` by default with zero live LLM calls):

```powershell
.\venv\Scripts\python.exe app.py
```

Then open the local URL printed in the terminal (e.g., `http://127.0.0.1:7860`).


---

## IFEval Feedback-Granularity Study — Summary & Main Results

This study evaluates how feedback granularity affects verifiable instruction following on 100 prompts (145 instructions) from `google/IFEval` using `qwen2.5:7b` via Ollama (`temperature=0.0` for deterministic generation/refinement, `0.7` for `B3` sampling). Across seven methods—single-shot baseline (`B1`), unguided self-critique (`B2`), best-of-3 checker selection (`B3`), three levels of programmatic checker feedback (`P-vague`, `P-names`, `P-full`), and LLM-as-a-judge (`L-full`)—providing full constraint-level checker feedback (`P-full`) raises strict prompt-level accuracy from `72.0%` (`B1`) to `91.0%` (`P-full`) at `1.49` average LLM calls.

### Main Results (`results/main_table_full.csv`)

| Method | Checker-assisted (`uses_checker`) | Prompts | Instructions | Strict Prompt Acc (95% CI) | Loose Prompt Acc | Strict Inst Acc | Loose Inst Acc | Avg Calls | Avg Tokens | Tokens vs B1 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1` | No (`False`) | 100 | 145 | 0.72 (0.63–0.81) | 0.74 | 0.7862 | 0.8069 | 1.00 | 434.21 | 1.00× |
| `B2` | No (`False`) | 100 | 145 | 0.73 (0.64–0.81) | 0.75 | 0.7931 | 0.8069 | 5.00 | 4288.93 | 9.88× |
| `B3 (checker)` | Yes (`True`) | 100 | 145 | 0.84 (0.76–0.91) | 0.86 | 0.8828 | 0.9034 | 3.00 | 1209.65 | 2.79× |
| `P-vague` | Yes (`True`) | 100 | 145 | 0.82 (0.74–0.89) | 0.83 | 0.8483 | 0.8621 | 1.64 | 1367.66 | 3.15× |
| `P-names` | Yes (`True`) | 100 | 145 | 0.84 (0.76–0.91) | 0.84 | 0.8828 | 0.8828 | 1.62 | 1322.16 | 3.04× |
| `P-full` | Yes (`True`) | 100 | 145 | 0.91 (0.85–0.96) | 0.91 | 0.9172 | 0.9241 | 1.49 | 1212.54 | 2.79× |
| `L-full` | No (`False`) | 100 | 145 | 0.72 (0.63–0.81) | 0.74 | 0.7793 | 0.8000 | 2.42 | 1543.33 | 3.55× |

> **Note:** All methods marked **"checker-assisted"** (`B3 (checker)`, `P-vague`, `P-names`, and `P-full`) use the official IFEval checker during generation for feedback or candidate selection, and the same IFEval checker scores all final outputs.
