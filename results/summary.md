# IFEval Feedback Study — Results Summary

This file explains every output table and chart in plain language using the exact observed numbers.

## 1. Main Results (`main_table.csv` & `cost_vs_accuracy.png`)

- **What it shows:** Accuracy and cost for each method. *Prompt-level* means ALL rules in a prompt passed; *instruction-level* counts individual rules. *Strict* checks exact output; *loose* allows minor formatting wrappers (like removing a preamble line or markdown asterisks).
- **Last-round vs. Oracle:** Standard rows use the method's actual final answer. Rows marked `(oracle)` pick the highest-scoring round or sample using the official checker (upper bound).

- **B1** (single_shot, no checker): Strict prompt accuracy = **72.0%** (95% CI [63.0%, 81.0%]), Loose prompt = 74.0%, Strict instruction = 78.6%, Avg calls = 1.00, Avg tokens = 434.
- **B2** (last_round, no checker): Strict prompt accuracy = **73.0%** (95% CI [64.0%, 81.0%]), Loose prompt = 75.0%, Strict instruction = 79.3%, Avg calls = 5.00, Avg tokens = 4289.
- **B2 (oracle)** (best_round_oracle, no checker): Strict prompt accuracy = **80.0%** (95% CI [72.0%, 88.0%]), Loose prompt = 81.0%, Strict instruction = 84.8%, Avg calls = 5.00, Avg tokens = 4289.
- **B3 (checker)** (oracle_best_of_3, checker-assisted): Strict prompt accuracy = **84.0%** (95% CI [76.0%, 91.0%]), Loose prompt = 86.0%, Strict instruction = 88.3%, Avg calls = 3.00, Avg tokens = 1210.
- **P-vague** (last_round, checker-assisted): Strict prompt accuracy = **82.0%** (95% CI [74.0%, 89.0%]), Loose prompt = 83.0%, Strict instruction = 84.8%, Avg calls = 1.64, Avg tokens = 1368.
- **P-vague (oracle)** (best_round_oracle, checker-assisted): Strict prompt accuracy = **82.0%** (95% CI [74.0%, 89.0%]), Loose prompt = 83.0%, Strict instruction = 85.5%, Avg calls = 1.64, Avg tokens = 1368.
- **P-names** (last_round, checker-assisted): Strict prompt accuracy = **84.0%** (95% CI [76.0%, 91.0%]), Loose prompt = 84.0%, Strict instruction = 88.3%, Avg calls = 1.62, Avg tokens = 1322.
- **P-names (oracle)** (best_round_oracle, checker-assisted): Strict prompt accuracy = **84.0%** (95% CI [76.0%, 91.0%]), Loose prompt = 84.0%, Strict instruction = 89.0%, Avg calls = 1.62, Avg tokens = 1322.
- **P-full** (last_round, checker-assisted): Strict prompt accuracy = **91.0%** (95% CI [85.0%, 96.0%]), Loose prompt = 91.0%, Strict instruction = 91.7%, Avg calls = 1.49, Avg tokens = 1213.
- **P-full (oracle)** (best_round_oracle, checker-assisted): Strict prompt accuracy = **91.0%** (95% CI [85.0%, 96.0%]), Loose prompt = 91.0%, Strict instruction = 93.1%, Avg calls = 1.49, Avg tokens = 1213.
- **L-full** (last_round, no checker): Strict prompt accuracy = **72.0%** (95% CI [63.0%, 81.0%]), Loose prompt = 74.0%, Strict instruction = 77.9%, Avg calls = 2.42, Avg tokens = 1543.
- **L-full (oracle)** (best_round_oracle, no checker): Strict prompt accuracy = **72.0%** (95% CI [63.0%, 81.0%]), Loose prompt = 74.0%, Strict instruction = 78.6%, Avg calls = 2.42, Avg tokens = 1543.

## 2. Accuracy by Round (`per_round.csv` & `accuracy_by_round.png`)

- **What it shows:** How strict prompt-level accuracy changes from Round 0 (shared initial answer) through Round 1, 2, and 3 (B2 runs 2 rounds; P-* and L-full run up to 3 rounds, carrying forward prompts that already passed and stopped early).

- **B2:** R0: 72.0%, R1: 71.0%, R2: 73.0%
- **P-vague:** R0: 72.0%, R1: 82.0%, R2: 82.0%, R3: 82.0%
- **P-names:** R0: 72.0%, R1: 82.0%, R2: 84.0%, R3: 84.0%
- **P-full:** R0: 72.0%, R1: 88.0%, R2: 91.0%, R3: 91.0%
- **L-full:** R0: 72.0%, R1: 72.0%, R2: 72.0%, R3: 72.0%

## 3. Fixed vs. Broken Rules (`fix_break.csv` — RQ3)

- **What it shows:** Comparing Round 0 against the final response across individual instructions: **fixed** (`fail -> pass`) vs. **broken** (`pass -> fail`, i.e., regressions introduced during rewriting).

- **B2:** Fixed 8/31 (25.8% of initial failures), Broke 7/114 (6.1% of initially passing rules), Net gain = +1 instructions.
- **P-vague:** Fixed 10/31 (32.3% of initial failures), Broke 1/114 (0.9% of initially passing rules), Net gain = +9 instructions.
- **P-names:** Fixed 15/31 (48.4% of initial failures), Broke 1/114 (0.9% of initially passing rules), Net gain = +14 instructions.
- **P-full:** Fixed 20/31 (64.5% of initial failures), Broke 1/114 (0.9% of initially passing rules), Net gain = +19 instructions.
- **L-full:** Fixed 0/31 (0.0% of initial failures), Broke 1/114 (0.9% of initially passing rules), Net gain = -1 instructions.

## 4. Instruction Types (`per_type.csv` & `per_type_heatmap.png` — RQ4)

- **What it shows:** Strict accuracy broken down by specific IFEval instruction ID (e.g. `length_constraints:number_words`).

- **Hardest instruction types under `P-full`:**
  - `length_constraints:nth_paragraph_first_word`: 50.0% (2/4)
  - `combination:repeat_prompt`: 57.1% (4/7)
  - `keywords:letter_frequency`: 60.0% (3/5)
  - `length_constraints:number_words`: 72.7% (8/11)
  - `keywords:existence`: 85.7% (6/7)

## 5. Statistical Significance (`significance.csv`)

- **What it shows:** Paired exact McNemar tests on prompt-level strict pass/fail. `a_only_pass` is prompts where Method A passed and Method B failed; `b_only_pass` is the reverse. A p-value below `0.05` indicates a statistically significant difference.

- **B2 vs B1:** 73.0% vs 72.0% (diff +1.0 pp, discordant 7 vs 6, p = 1.0000, significant: no).
- **B3 (checker) vs B1:** 84.0% vs 72.0% (diff +12.0 pp, discordant 12 vs 0, p = 0.0005, significant: YES (p < 0.05)).
- **P-vague vs B1:** 82.0% vs 72.0% (diff +10.0 pp, discordant 10 vs 0, p = 0.0020, significant: YES (p < 0.05)).
- **P-names vs B1:** 84.0% vs 72.0% (diff +12.0 pp, discordant 12 vs 0, p = 0.0005, significant: YES (p < 0.05)).
- **P-full vs B1:** 91.0% vs 72.0% (diff +19.0 pp, discordant 19 vs 0, p = 0.0000, significant: YES (p < 0.05)).
- **L-full vs B1:** 72.0% vs 72.0% (diff +0.0 pp, discordant 0 vs 0, p = 1.0000, significant: no).
- **P-full vs P-vague:** 91.0% vs 82.0% (diff +9.0 pp, discordant 9 vs 0, p = 0.0039, significant: YES (p < 0.05)).
- **P-full vs L-full:** 91.0% vs 72.0% (diff +19.0 pp, discordant 19 vs 0, p = 0.0000, significant: YES (p < 0.05)).
- **P-full vs B3 (checker):** 91.0% vs 84.0% (diff +7.0 pp, discordant 9 vs 2, p = 0.0654, significant: no).
