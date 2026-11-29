"""Dataset loader for google/IFEval with deterministic subset sampling."""

from __future__ import annotations

import json
import os
import random
from typing import Any

from datasets import load_dataset

from checker import clean_kwargs

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_HF_CACHE_DIR = os.path.join(_PROJECT_DIR, ".hf_cache")
_LOCAL_JSONL_CACHE = os.path.join(_HF_CACHE_DIR, "ifeval_train.jsonl")


def _load_all_ifeval_rows() -> list[dict[str, Any]]:
    """Load all google/IFEval rows, using local JSONL cache if already fetched."""
    if os.path.exists(_LOCAL_JSONL_CACHE):
        rows: list[dict[str, Any]] = []
        with open(_LOCAL_JSONL_CACHE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if rows:
            return rows

    ds = load_dataset("google/IFEval", split="train", cache_dir=_HF_CACHE_DIR)
    rows = []
    os.makedirs(_HF_CACHE_DIR, exist_ok=True)
    with open(_LOCAL_JSONL_CACHE, "w", encoding="utf-8") as f:
        for row in ds:
            item = {
                "key": int(row["key"]),
                "prompt": row["prompt"],
                "instruction_id_list": list(row["instruction_id_list"]),
                "kwargs": [clean_kwargs(kw) for kw in row["kwargs"]],
            }
            rows.append(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return rows


def load_ifeval_subset(n: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """Load google/IFEval and return a deterministic random subset of n prompts.

    Shuffles all dataset indices with the given seed and takes the first n items,
    so smaller runs (e.g. n=10) are an exact prefix of larger runs (e.g. n=100).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")

    all_rows = _load_all_ifeval_rows()
    total = len(all_rows)
    if n > total:
        raise ValueError(f"Requested n={n}, but google/IFEval only has {total} prompts.")

    indices = list(range(total))
    rng = random.Random(seed)
    rng.shuffle(indices)
    chosen_indices = indices[:n]

    return [all_rows[idx] for idx in chosen_indices]
