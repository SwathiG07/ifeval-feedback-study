"""Experimental feedback and baseline methods for IFEval."""

from __future__ import annotations

import json
import re
from typing import Any

import checker
import llm

ALL_METHODS = ["B1", "B2", "B3", "P-vague", "P-names", "P-full", "L-full"]


def _accumulate_tokens(acc: dict[str, Any], resp: dict[str, Any]) -> None:
    """Add token counts from one llm() result into an accumulator dict."""
    acc["prompt_tokens"] += int(resp["prompt_tokens"])
    acc["completion_tokens"] += int(resp["completion_tokens"])
    acc["total_tokens"] += int(resp["total_tokens"])
    if resp.get("tokens_estimated"):
        acc["any_tokens_estimated"] = True
    if not resp.get("cached"):
        acc["live_api_calls"] += 1
    acc["num_llm_calls"] += 1


def _init_token_acc() -> dict[str, Any]:
    return {
        "num_llm_calls": 0,
        "live_api_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "any_tokens_estimated": False,
    }


def _build_rewrite_prompt(
    original_prompt: str,
    previous_response: str,
    feedback: str,
) -> str:
    """Build a uniform rewrite prompt for all refinement methods."""
    return (
        "You must rewrite the previous response so that it satisfies all requirements "
        "in the original prompt and fixes the issues noted in the feedback.\n\n"
        "Original Prompt:\n"
        "<<<ORIGINAL_PROMPT>>>\n"
        f"{original_prompt}\n"
        "<<<END_ORIGINAL_PROMPT>>>\n\n"
        "Previous Response:\n"
        "<<<PREVIOUS_RESPONSE>>>\n"
        f"{previous_response}\n"
        "<<<END_PREVIOUS_RESPONSE>>>\n\n"
        "Feedback:\n"
        "<<<FEEDBACK>>>\n"
        f"{feedback}\n"
        "<<<END_FEEDBACK>>>\n\n"
        "Output ONLY the COMPLETE rewritten response. Do not include any commentary, "
        "explanation, preamble, or meta-notes."
    )


def _build_critique_prompt(original_prompt: str, response: str) -> str:
    """Build self-critique prompt for B2 (no checker information is given)."""
    return (
        "Carefully evaluate whether the response below follows EVERY instruction, "
        "formatting rule, length rule, keyword rule, and constraint in the original prompt.\n\n"
        "Original Prompt:\n"
        "<<<ORIGINAL_PROMPT>>>\n"
        f"{original_prompt}\n"
        "<<<END_ORIGINAL_PROMPT>>>\n\n"
        "Response:\n"
        "<<<RESPONSE>>>\n"
        f"{response}\n"
        "<<<END_RESPONSE>>>\n\n"
        "List any specific constraints or requirements that were violated or missed, "
        "and explain clearly what needs to be changed so the rewritten response satisfies "
        "every requirement. If everything is already satisfied, state that clearly."
    )


def _build_judge_prompt(
    original_prompt: str,
    response: str,
    all_descriptions: list[str],
) -> str:
    """Build LLM-as-a-judge prompt for L-full."""
    numbered_rules = "\n".join(
        f"{idx}. {desc}" for idx, desc in enumerate(all_descriptions, start=1)
    )
    return (
        "You are a strict instruction-following evaluator.\n"
        "Check whether the response satisfies EACH numbered constraint below.\n\n"
        "Original Prompt:\n"
        "<<<ORIGINAL_PROMPT>>>\n"
        f"{original_prompt}\n"
        "<<<END_ORIGINAL_PROMPT>>>\n\n"
        "Response:\n"
        "<<<RESPONSE>>>\n"
        f"{response}\n"
        "<<<END_RESPONSE>>>\n\n"
        "Constraints to evaluate:\n"
        f"{numbered_rules}\n\n"
        'Return ONLY a valid JSON object mapping each rule number (as a string, e.g. "1") '
        'to "pass" or "fail". Example: {"1": "pass", "2": "fail"}\n'
        "Do not include any explanation outside the JSON object."
    )


def _parse_judge_output(raw_text: str, num_rules: int) -> tuple[dict[int, bool], bool]:
    """Parse JSON {rule_number: pass/fail} from the LLM judge.

    Returns:
        (verdicts_by_1based_idx, parse_cleanly_ok)
    """
    text = raw_text.strip()
    # Strip optional markdown code fences.
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed_dict: dict[str, Any] | None = None
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        try:
            obj = json.loads(brace_match.group(0))
            if isinstance(obj, dict):
                parsed_dict = obj
        except json.JSONDecodeError:
            parsed_dict = None

    verdicts: dict[int, bool] = {}
    parse_ok = True

    if parsed_dict is not None:
        for k, v in parsed_dict.items():
            m = re.search(r"\d+", str(k))
            if not m:
                continue
            idx = int(m.group(0))
            if isinstance(v, bool):
                verdicts[idx] = v
            elif isinstance(v, (int, float)):
                verdicts[idx] = bool(v)
            else:
                val = str(v).strip().lower()
                if val in {"pass", "passed", "true", "yes", "1"}:
                    verdicts[idx] = True
                elif val in {"fail", "failed", "false", "no", "0"}:
                    verdicts[idx] = False
    else:
        parse_ok = False
        # Regex fallback for slightly malformed JSON.
        for m in re.finditer(
            r'["\']?(\d+)["\']?\s*[:=]\s*["\']?(pass|passed|fail|failed|true|false)["\']?',
            text,
            flags=re.IGNORECASE,
        ):
            idx = int(m.group(1))
            val = m.group(2).lower()
            verdicts[idx] = val in {"pass", "passed", "true"}

    # Ensure every expected rule index 1..num_rules has a verdict.
    for idx in range(1, num_rules + 1):
        if idx not in verdicts:
            parse_ok = False
            verdicts[idx] = False

    return verdicts, parse_ok


def _get_shared_round0(example: dict[str, Any], acc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return the shared temperature=0 Round 0 response (reused from cache) and its check."""
    res0 = llm.llm(example["prompt"], temperature=0.0, sample_index=0)
    _accumulate_tokens(acc, res0)
    resp_text = res0["text"]
    check0 = checker.check_response(example, resp_text)
    return resp_text, check0


def _pick_best_index(checks: list[dict[str, Any]]) -> int:
    """Pick the index of the candidate passing the most strict instructions."""
    best_idx = 0
    best_score = (-1, -1, -1)
    for idx, chk in enumerate(checks):
        score = (
            1 if chk["strict_follow_all"] else 0,
            sum(chk["strict_follow_list"]),
            sum(chk["loose_follow_list"]),
        )
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _run_b1(example: dict[str, Any]) -> dict[str, Any]:
    acc = _init_token_acc()
    r0, c0 = _get_shared_round0(example, acc)
    return {
        "method": "B1",
        "key": example["key"],
        "is_oracle_method": False,
        "final_response": r0,
        "final_check": c0,
        "oracle_best_response": r0,
        "oracle_best_check": c0,
        "per_round_responses": [r0],
        "per_round_checks": [c0],
        "stopped_reason": "single_shot",
        "anomalies": [],
        **acc,
    }


def _run_b2(example: dict[str, Any], rounds: int = 2) -> dict[str, Any]:
    acc = _init_token_acc()
    r0, c0 = _get_shared_round0(example, acc)
    responses = [r0]
    checks = [c0]
    critiques: list[str] = []

    current_resp = r0
    for _ in range(rounds):
        critique_prompt = _build_critique_prompt(example["prompt"], current_resp)
        crit_res = llm.llm(critique_prompt, temperature=0.0, sample_index=0)
        _accumulate_tokens(acc, crit_res)
        critiques.append(crit_res["text"])

        rewrite_prompt = _build_rewrite_prompt(
            original_prompt=example["prompt"],
            previous_response=current_resp,
            feedback=crit_res["text"],
        )
        rew_res = llm.llm(rewrite_prompt, temperature=0.0, sample_index=0)
        _accumulate_tokens(acc, rew_res)
        current_resp = rew_res["text"]
        responses.append(current_resp)
        checks.append(checker.check_response(example, current_resp))

    best_idx = _pick_best_index(checks)
    return {
        "method": "B2",
        "key": example["key"],
        "is_oracle_method": False,
        "final_response": responses[-1],
        "final_check": checks[-1],
        "oracle_best_response": responses[best_idx],
        "oracle_best_check": checks[best_idx],
        "per_round_responses": responses,
        "per_round_checks": checks,
        "critiques": critiques,
        "stopped_reason": f"completed_{rounds}_rounds",
        "anomalies": [],
        **acc,
    }


def _run_b3(example: dict[str, Any], num_samples: int = 3) -> dict[str, Any]:
    acc = _init_token_acc()
    responses: list[str] = []
    checks: list[dict[str, Any]] = []

    for idx in range(num_samples):
        res = llm.llm(example["prompt"], temperature=0.7, sample_index=idx)
        _accumulate_tokens(acc, res)
        resp_text = res["text"]
        responses.append(resp_text)
        checks.append(checker.check_response(example, resp_text))

    best_idx = _pick_best_index(checks)
    return {
        "method": "B3",
        "key": example["key"],
        "is_oracle_method": True,
        "final_response": responses[best_idx],
        "final_check": checks[best_idx],
        "oracle_best_response": responses[best_idx],
        "oracle_best_check": checks[best_idx],
        "per_round_responses": responses,
        "per_round_checks": checks,
        "best_sample_index": best_idx,
        "stopped_reason": "oracle_best_of_3",
        "anomalies": [],
        **acc,
    }


def _run_program_feedback(
    example: dict[str, Any],
    mode: str,
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Run P-vague, P-names, or P-full using official checker feedback."""
    acc = _init_token_acc()
    r0, c0 = _get_shared_round0(example, acc)
    responses = [r0]
    checks = [c0]
    feedback_history: list[str] = []
    stopped_reason = f"max_rounds_{max_rounds}"

    current_resp = r0
    current_check = c0

    for _ in range(max_rounds):
        if current_check["strict_follow_all"]:
            stopped_reason = "all_rules_passed"
            break

        if mode == "P-vague":
            feedback = (
                "Some constraints were not satisfied. Rewrite the response so that it "
                "fully follows the original instructions."
            )
        elif mode == "P-names":
            failed_ids = "\n".join(
                f"- {inst_id}" for inst_id in current_check["failed_instruction_ids_strict"]
            )
            feedback = (
                "Some constraints were not satisfied. Failed constraint type IDs:\n"
                f"{failed_ids}\n"
                "Rewrite the response so that it fully follows the original instructions."
            )
        elif mode == "P-full":
            failed_descs = "\n".join(
                f"- {desc}" for desc in current_check["failed_descriptions_strict"]
            )
            feedback = (
                "Some constraints were not satisfied. Specifically, fix these failed constraints:\n"
                f"{failed_descs}\n"
                "Rewrite the response so that it fully follows the original instructions."
            )
        else:
            raise ValueError(f"Unknown program feedback mode: {mode}")

        feedback_history.append(feedback)
        rewrite_prompt = _build_rewrite_prompt(
            original_prompt=example["prompt"],
            previous_response=current_resp,
            feedback=feedback,
        )
        rew_res = llm.llm(rewrite_prompt, temperature=0.0, sample_index=0)
        _accumulate_tokens(acc, rew_res)

        current_resp = rew_res["text"]
        current_check = checker.check_response(example, current_resp)
        responses.append(current_resp)
        checks.append(current_check)

    if current_check["strict_follow_all"] and stopped_reason != "all_rules_passed":
        stopped_reason = "all_rules_passed"

    best_idx = _pick_best_index(checks)
    return {
        "method": mode,
        "key": example["key"],
        "is_oracle_method": False,
        "final_response": responses[-1],
        "final_check": checks[-1],
        "oracle_best_response": responses[best_idx],
        "oracle_best_check": checks[best_idx],
        "per_round_responses": responses,
        "per_round_checks": checks,
        "feedback_history": feedback_history,
        "stopped_reason": stopped_reason,
        "anomalies": [],
        **acc,
    }


def _run_l_full(example: dict[str, Any], max_rounds: int = 3) -> dict[str, Any]:
    """Run L-full: LLM judge identifies failed rules; checker is only used for scoring."""
    acc = _init_token_acc()
    r0, c0 = _get_shared_round0(example, acc)
    responses = [r0]
    checks = [c0]
    judge_history: list[dict[str, Any]] = []
    anomalies: list[str] = []
    stopped_reason = f"max_rounds_{max_rounds}"

    all_descriptions = c0["all_descriptions"]
    num_rules = len(all_descriptions)
    current_resp = r0

    for round_idx in range(1, max_rounds + 1):
        judge_prompt = _build_judge_prompt(
            original_prompt=example["prompt"],
            response=current_resp,
            all_descriptions=all_descriptions,
        )
        judge_res = llm.llm(judge_prompt, temperature=0.0, sample_index=0)
        _accumulate_tokens(acc, judge_res)

        verdicts, parse_ok = _parse_judge_output(judge_res["text"], num_rules=num_rules)
        if not parse_ok:
            anomalies.append(f"L-full round {round_idx} judge JSON parse fallback")

        failed_rule_indices = [
            idx for idx in range(1, num_rules + 1) if not verdicts.get(idx, False)
        ]
        judge_history.append(
            {
                "round": round_idx,
                "raw_judge_text": judge_res["text"],
                "verdicts": {str(k): v for k, v in verdicts.items()},
                "parse_ok": parse_ok,
                "failed_indices_1based": failed_rule_indices,
            }
        )

        if not failed_rule_indices:
            stopped_reason = "judge_all_passed"
            break

        failed_descs = "\n".join(
            f"- {all_descriptions[idx - 1]}" for idx in failed_rule_indices
        )
        feedback = (
            "The following constraints appear unsatisfied. Specifically, fix these failed constraints:\n"
            f"{failed_descs}\n"
            "Rewrite the response so that it fully follows the original instructions."
        )
        rewrite_prompt = _build_rewrite_prompt(
            original_prompt=example["prompt"],
            previous_response=current_resp,
            feedback=feedback,
        )
        rew_res = llm.llm(rewrite_prompt, temperature=0.0, sample_index=0)
        _accumulate_tokens(acc, rew_res)

        current_resp = rew_res["text"]
        responses.append(current_resp)
        # Official checker is ONLY stored for evaluation, never shown to the model.
        checks.append(checker.check_response(example, current_resp))

    best_idx = _pick_best_index(checks)
    return {
        "method": "L-full",
        "key": example["key"],
        "is_oracle_method": False,
        "final_response": responses[-1],
        "final_check": checks[-1],
        "oracle_best_response": responses[best_idx],
        "oracle_best_check": checks[best_idx],
        "per_round_responses": responses,
        "per_round_checks": checks,
        "judge_history": judge_history,
        "stopped_reason": stopped_reason,
        "anomalies": anomalies,
        **acc,
    }


def run_method(method_name: str, example: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a single prompt through the requested method."""
    if method_name == "B1":
        return _run_b1(example)
    if method_name == "B2":
        return _run_b2(example, rounds=2)
    if method_name == "B3":
        return _run_b3(example, num_samples=3)
    if method_name in {"P-vague", "P-names", "P-full"}:
        return _run_program_feedback(example, mode=method_name, max_rounds=3)
    if method_name == "L-full":
        return _run_l_full(example, max_rounds=3)
    raise ValueError(f"Unknown method: {method_name!r}. Valid methods: {ALL_METHODS}")
