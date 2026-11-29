"""Wrapper around the vendored Google Research IFEval checker."""

from __future__ import annotations

import os
import sys
from typing import Any

import nltk

from ifeval_checker import evaluation_lib
from ifeval_checker import instructions_registry

_VENV_NLTK_DIR = os.path.join(sys.prefix, "nltk_data")
if _VENV_NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, _VENV_NLTK_DIR)


def ensure_nltk_data() -> None:
    """Verify required NLTK tokenizers are available, downloading if missing."""
    required = [
        ("tokenizers/punkt/english.pickle", "punkt"),
        ("tokenizers/punkt_tab/english/", "punkt_tab"),
    ]
    for resource_path, package_name in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            os.makedirs(_VENV_NLTK_DIR, exist_ok=True)
            nltk.download(package_name, download_dir=_VENV_NLTK_DIR, quiet=True)


def clean_kwargs(raw_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Remove None-valued keys added by Hugging Face Arrow struct schemas."""
    if not raw_kwargs:
        return {}
    return {k: v for k, v in raw_kwargs.items() if v is not None}


def build_instruction_description(
    instruction_id: str,
    raw_kwargs: dict[str, Any] | None,
    prompt: str = "",
) -> str:
    """Return the concrete natural-language description for one IFEval rule."""
    instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
    instruction = instruction_cls(instruction_id)
    kwargs = clean_kwargs(raw_kwargs)
    description = instruction.build_description(**kwargs)
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        description = instruction.build_description(prompt=prompt)
    return description


def check_response(example: dict[str, Any], response: str) -> dict[str, Any]:
    """Run official IFEval strict and loose checks on a single response.

    Args:
        example: Dict with keys 'key', 'prompt', 'instruction_id_list', 'kwargs'.
        response: Model output text to evaluate.

    Returns:
        Dict containing strict/loose pass booleans, per-instruction booleans,
        failed instruction IDs, and concrete rule descriptions.
    """
    ensure_nltk_data()
    cleaned_kwargs_list = [clean_kwargs(kw) for kw in example["kwargs"]]

    inp = evaluation_lib.InputExample(
        key=example["key"],
        instruction_id_list=list(example["instruction_id_list"]),
        prompt=example["prompt"],
        kwargs=cleaned_kwargs_list,
    )
    prompt_to_response = {inp.prompt: response}

    strict_out = evaluation_lib.test_instruction_following_strict(inp, prompt_to_response)
    loose_out = evaluation_lib.test_instruction_following_loose(inp, prompt_to_response)

    all_descriptions = [
        build_instruction_description(inst_id, kw, prompt=inp.prompt)
        for inst_id, kw in zip(inp.instruction_id_list, cleaned_kwargs_list)
    ]

    failed_indices_strict = [
        idx for idx, passed in enumerate(strict_out.follow_instruction_list) if not passed
    ]
    failed_ids_strict = [inp.instruction_id_list[idx] for idx in failed_indices_strict]
    failed_descs_strict = [all_descriptions[idx] for idx in failed_indices_strict]

    return {
        "strict_follow_all": bool(strict_out.follow_all_instructions),
        "strict_follow_list": [bool(x) for x in strict_out.follow_instruction_list],
        "loose_follow_all": bool(loose_out.follow_all_instructions),
        "loose_follow_list": [bool(x) for x in loose_out.follow_instruction_list],
        "instruction_id_list": list(inp.instruction_id_list),
        "all_descriptions": all_descriptions,
        "failed_indices_strict": failed_indices_strict,
        "failed_instruction_ids_strict": failed_ids_strict,
        "failed_descriptions_strict": failed_descs_strict,
    }
