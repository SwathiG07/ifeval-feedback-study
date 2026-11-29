# Degeneration Check

_Compares Round 0 vs Final response on three metrics for all refinement methods._

**Flags:** `rf_unique_ratio < 0.2` OR `rf_non_word_frac > 0.5`

## Flagged Responses

- **P-vague key=1300** (3 rounds): non_word_frac=1.000 > 0.5
- **P-vague key=1643** (3 rounds): non_word_frac=0.952 > 0.5
- **P-vague key=1675** (3 rounds): non_word_frac=0.520 > 0.5
- **P-vague key=1823** (1 rounds): unique_ratio=0.145 < 0.2
- **P-vague key=3608** (3 rounds): unique_ratio=0.061 < 0.2; non_word_frac=0.704 > 0.5
- **P-names key=1300** (3 rounds): non_word_frac=1.000 > 0.5
- **P-names key=1675** (3 rounds): non_word_frac=0.581 > 0.5
- **P-names key=1823** (1 rounds): unique_ratio=0.194 < 0.2
- **P-names key=3608** (3 rounds): unique_ratio=0.031 < 0.2
- **P-full key=1300** (3 rounds): non_word_frac=1.000 > 0.5
- **P-full key=1823** (2 rounds): unique_ratio=0.140 < 0.2
- **P-full key=3608** (3 rounds): unique_ratio=0.035 < 0.2

## Count per Method

| Method | Flagged | Total refined |
| --- | --- | --- |
| P-full | 3 | 28 |
| P-names | 4 | 28 |
| P-vague | 5 | 28 |

## Methodology

- **unique_ratio**: `len(set(tokens)) / len(tokens)` using `re.findall(r"[a-zA-Z']+", text.lower())`
- **4gram_coverage**: `(best_repeated_4gram_count × 4) / len(tokens)` (repetition proxy)
- **non_word_frac**: fraction of tokens not in NLTK `words` corpus (en)
- Analysed: P-vague, P-names, P-full, only prompts where `len(per_round_responses) >= 2`