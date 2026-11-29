"""Post-hoc audit checks (zero LLM calls, read-only on llm_cache.db & protected CSVs).

1. Key 19 under P-full: exact refinement prompt text and cache keys for rounds 1, 2, 3.
2. Identical consecutive refinement rounds across P-vague, P-names, P-full.
3. results/quality_adjusted.csv across all 7 methods.
4. Rebuild results/handoff_for_review.md and submission.zip + secret scan.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import zipfile
from pathlib import Path

import nltk
import pandas as pd

import llm
import methods

PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results"
RAW_PATH = RESULTS / "raw_responses.jsonl"
CACHE_DB = PROJECT / "llm_cache.db"
HF_CACHE = PROJECT / ".hf_cache" / "ifeval_train.jsonl"

nltk_dir = PROJECT / "venv" / "nltk_data"
if nltk_dir.exists() and str(nltk_dir) not in nltk.data.path:
    nltk.data.path.insert(0, str(nltk_dir))

from nltk.corpus import words as nltk_words_corpus  # noqa: E402

NLTK_WORDS = set(w.lower() for w in nltk_words_corpus.words())

# Guard protected CSVs
PROTECTED_CSVS = [
    "main_table_full.csv",
    "significance_full.csv",
    "fix_break_full.csv",
    "per_round_full.csv",
]
guard_before = {
    f: (RESULTS / f).read_text(encoding="utf-8") for f in PROTECTED_CSVS
}

# Load dataset & raw records
hf_rows = [json.loads(l) for l in HF_CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
ds_by_key = {int(r["key"]): r for r in hf_rows}

by_method: dict[str, dict[int, dict]] = {}
with RAW_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        by_method.setdefault(rec["method"], {})[int(rec["key"])] = rec

# Open cache DB read-only
conn = sqlite3.connect(f"file:{CACHE_DB}?mode=ro", uri=True)
prov_rows = conn.execute("SELECT DISTINCT provider, model FROM llm_cache").fetchall()
if len(prov_rows) != 1:
    print(f"Note: distinct (provider, model) in cache = {prov_rows}")
# Prefer the ollama / qwen2.5:7b entry if multiple exist
provider, model = prov_rows[0]
for p, m in prov_rows:
    if "qwen" in m.lower() or "ollama" in p.lower():
        provider, model = p, m
        break

# =============================================================================
# 1. Key 19 under P-full: exact refinement prompt text & cache keys (R1, R2, R3)
# =============================================================================
print("=" * 70)
print("TASK 1: Key 19 under P-full — refinement prompts & cache keys (R1, R2, R3)")
print("=" * 70)
rec19 = by_method["P-full"][19]
orig_prompt19 = ds_by_key[19]["prompt"]
resps19 = rec19["per_round_responses"]
fb19 = rec19["feedback_history"]

r_prompts: dict[int, str] = {}
r_keys: dict[int, str] = {}

for rnd in (1, 2, 3):
    prev_resp = resps19[rnd - 1]
    fb = fb19[rnd - 1]
    rw_prompt = methods._build_rewrite_prompt(
        original_prompt=orig_prompt19,
        previous_response=prev_resp,
        feedback=fb,
    )
    ck = llm.make_cache_key(provider, model, rw_prompt, 0.0, 0)
    row = conn.execute(
        "SELECT cache_key, created_at, prompt_tokens, completion_tokens FROM llm_cache WHERE cache_key = ?",
        (ck,),
    ).fetchone()
    r_prompts[rnd] = rw_prompt
    r_keys[rnd] = ck
    print(f"\n--- Round {rnd} ---")
    print(f"Cache key : {ck}")
    print(f"In DB?    : {row is not None} (created_at={row[1] if row else None}, pt={row[2] if row else None}, ct={row[3] if row else None})")
    print("Exact refinement prompt text:")
    print(rw_prompt)

r2_eq_r1 = r_prompts[2] == r_prompts[1]
r3_eq_r1 = r_prompts[3] == r_prompts[1]
same_cache_entry = (r_keys[1] == r_keys[2] == r_keys[3])
print("\n--- Summary for Key 19 ---")
print(f"Round 2 prompt identical to Round 1? : {r2_eq_r1}")
print(f"Round 3 prompt identical to Round 1? : {r3_eq_r1}")
print(f"All 3 cache keys identical (same cache entry)? : {same_cache_entry}")
print(f"Distinct cache entries across R1, R2, R3: {len(set(r_keys.values()))}")

conn.close()

# =============================================================================
# 2. Identical consecutive refinement rounds (P-vague, P-names, P-full)
# =============================================================================
print("\n" + "=" * 70)
print("TASK 2: Repeated-response refinement rounds across P-vague, P-names, P-full")
print("=" * 70)
REFINEMENT_METHODS = ["P-vague", "P-names", "P-full"]
repeat_summary = []
for m in REFINEMENT_METHODS:
    total_refinement_rounds = 0
    repeated_rounds = 0
    repeated_prompts = 0
    repeated_llm_calls = 0
    repeated_keys: list[tuple[int, int]] = []
    for key, rec in sorted(by_method[m].items()):
        resps = rec["per_round_responses"]
        had_repeat = False
        for rnd in range(1, len(resps)):
            total_refinement_rounds += 1
            if resps[rnd] == resps[rnd - 1]:
                repeated_rounds += 1
                repeated_llm_calls += 1  # 1 LLM call per refinement round in P-*
                repeated_keys.append((key, rnd))
                had_repeat = True
        if had_repeat:
            repeated_prompts += 1
    repeat_summary.append({
        "method": m,
        "total_refinement_rounds": total_refinement_rounds,
        "repeated_rounds": repeated_rounds,
        "prompts_with_repeat": repeated_prompts,
        "llm_calls_used_by_repeated_rounds": repeated_llm_calls,
    })
    print(
        f"{m:8s}: repeated_rounds={repeated_rounds} / {total_refinement_rounds} "
        f"(prompts={repeated_prompts}), llm_calls={repeated_llm_calls}"
    )

# =============================================================================
# 3. results/quality_adjusted.csv across all 7 methods
# =============================================================================
print("\n" + "=" * 70)
print("TASK 3: Quality-adjusted accuracy (results/quality_adjusted.csv)")
print("=" * 70)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _unique_ratio(tokens: list[str]) -> float:
    return 1.0 if not tokens else len(set(tokens)) / len(tokens)


def _non_word_fraction(tokens: list[str]) -> float:
    return 0.0 if not tokens else sum(1 for t in tokens if t not in NLTK_WORDS) / len(tokens)


ALL_METHODS = ["B1", "B2", "B3", "P-vague", "P-names", "P-full", "L-full"]
qa_rows = []
for m in ALL_METHODS:
    recs = sorted(by_method[m].items())
    n = len(recs)
    strict_passes = 0
    flagged_finals = 0
    flagged_passed_strict = 0
    flagged_pass_keys: list[int] = []

    for key, rec in recs:
        passed = bool(rec["final_check"]["strict_follow_all"])
        if passed:
            strict_passes += 1

        toks = _tokenize(rec["final_response"])
        uniq = _unique_ratio(toks)
        nonw = _non_word_fraction(toks)
        is_degen = (uniq < 0.2) or (nonw > 0.5)
        if is_degen:
            flagged_finals += 1
            if passed:
                flagged_passed_strict += 1
                flagged_pass_keys.append(key)

    strict_acc = strict_passes / n
    qa_acc = (strict_passes - flagged_passed_strict) / n
    qa_rows.append({
        "method": m,
        "n_prompts": n,
        "strict_prompt_acc": round(strict_acc, 4),
        "flagged_degenerate_finals": flagged_finals,
        "flagged_passed_strict": flagged_passed_strict,
        "quality_adjusted_acc": round(qa_acc, 4),
        "flagged_pass_keys": ";".join(str(k) for k in flagged_pass_keys),
    })

qa_df = pd.DataFrame(qa_rows)
(RESULTS / "quality_adjusted.csv").write_text(qa_df.to_csv(index=False), encoding="utf-8")
print(qa_df.to_string(index=False))

# =============================================================================
# 4. Rebuild results/handoff_for_review.md and submission.zip + secret scan
# =============================================================================
print("\n" + "=" * 70)
print("TASK 4: Rebuild handoff_for_review.md & submission.zip + secret scan")
print("=" * 70)

KEY_PATTERN = re.compile(
    r"gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9\-_]{20,}|Bearer\s+[A-Za-z0-9\-_\.]{20,}"
)


def _redact(text: str) -> tuple[str, int]:
    hits = KEY_PATTERN.findall(text)
    return KEY_PATTERN.sub("[REDACTED]", text), len(hits)


def _csv_to_md_table(csv_path: Path) -> str:
    df = pd.read_csv(csv_path)
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [str(v) if not (isinstance(v, float) and v != v) else "" for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


sections = [
    ("report_facts.md",       RESULTS / "report_facts.md",       "text"),
    ("pfull_failures.md",     RESULTS / "pfull_failures.md",     "text"),
    ("consistency_check.md",  RESULTS / "consistency_check.md",  "text"),
    ("degeneration_check.md", RESULTS / "degeneration_check.md", "text"),
    ("quality_adjusted.csv",  RESULTS / "quality_adjusted.csv",  "csv"),
    ("significance_full.csv", RESULTS / "significance_full.csv", "csv"),
    ("main_table_full.csv",   RESULTS / "main_table_full.csv",   "csv"),
    ("per_round_full.csv",    RESULTS / "per_round_full.csv",    "csv"),
    ("fix_break_full.csv",    RESULTS / "fix_break_full.csv",    "csv"),
    ("run_metadata.json",     RESULTS / "run_metadata.json",     "json"),
]

handoff_lines = [
    "# Handoff for Review\n",
    "_Assembled by post_checks.py. Verbatim contents; potential secrets redacted._\n",
]
total_redacted = 0
for heading, path, kind in sections:
    handoff_lines.append(f"\n---\n\n## {heading}\n")
    if not path.exists():
        handoff_lines.append(f"_File not found: {path}_\n")
        continue
    if kind == "csv":
        content = _csv_to_md_table(path)
    elif kind == "json":
        content = f"```json\n{path.read_text(encoding='utf-8')}\n```"
    else:
        content = path.read_text(encoding="utf-8")
    content, n = _redact(content)
    total_redacted += n
    handoff_lines.append(content)

handoff_path = RESULTS / "handoff_for_review.md"
handoff_path.write_text("\n".join(handoff_lines), encoding="utf-8")
print(f"Wrote {handoff_path.name} ({handoff_path.stat().st_size / 1024:.1f} KB), {total_redacted} redaction(s)")

ZIP_PATH = PROJECT / "submission.zip"
EXCLUDE_DIRS = {"venv", "__pycache__", ".git"}
EXCLUDE_FILES = {".env", ".env.txt", "submission.zip"}


def _collect(root: Path, arc_prefix: str = "") -> list[tuple[Path, str]]:
    pairs = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(d in EXCLUDE_DIRS for d in rel.parts):
            continue
        if p.name in EXCLUDE_FILES:
            continue
        arcname = (arc_prefix + "/" + str(rel).replace("\\", "/")).lstrip("/")
        pairs.append((p, arcname))
    return pairs


all_pairs: list[tuple[Path, str]] = []
for f in sorted(PROJECT.glob("*.py")):
    all_pairs.append((f, f.name))
for d_name in ["ifeval_checker", "results"]:
    d = PROJECT / d_name
    if d.is_dir():
        all_pairs.extend(_collect(d, d_name))

hf_jsonl = PROJECT / ".hf_cache" / "ifeval_train.jsonl"
if hf_jsonl.exists():
    all_pairs.append((hf_jsonl, ".hf_cache/ifeval_train.jsonl"))

for fname in [
    "README.md",
    "requirements.txt",
    "requirements.lock.txt",
    ".env.example",
    ".gitignore",
    "llm_cache.db",
]:
    p = PROJECT / fname
    if p.exists():
        all_pairs.append((p, fname))

seen: set[str] = set()
deduped = []
for p, arcname in all_pairs:
    if arcname not in seen:
        seen.add(arcname)
        deduped.append((p, arcname))
all_pairs = deduped

with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for absp, arcname in all_pairs:
        zf.write(str(absp), arcname)

zip_bytes = ZIP_PATH.stat().st_size
zip_mb = zip_bytes / 1024 / 1024
print(f"submission.zip: {zip_mb:.2f} MB ({zip_bytes:,} bytes, {len(all_pairs)} files)")

TEXT_EXTS = {".py", ".txt", ".md", ".csv", ".json", ".example", ".gitignore", ""}
secret_hits = []
with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    for info in zf.infolist():
        ext = os.path.splitext(info.filename)[1].lower()
        if ext not in TEXT_EXTS and ext:
            continue
        raw = zf.read(info.filename).decode("utf-8", errors="replace")
        if KEY_PATTERN.search(raw):
            secret_hits.append(info.filename)

scan_result = "PASS" if not secret_hits else f"FAIL ({len(secret_hits)} hits)"
print(f"Secret scan: {scan_result}")
if secret_hits:
    for h in secret_hits:
        print(f"  Hit in: {h} [value not printed]")

# Guard check
for fname in PROTECTED_CSVS:
    if (RESULTS / fname).read_text(encoding="utf-8") != guard_before[fname]:
        print(f"ERROR: protected CSV modified: {fname}")
        sys.exit(1)
print("Protected CSV guard: ALL UNCHANGED")
