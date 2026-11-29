"""Stage 1 verification: test vendored IFEval checker, dataset loader, and LLM cache."""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import checker
import data
import llm


def test_checker_three_handwritten_responses() -> None:
    """Run the official IFEval checker on 3 hand-written test cases."""
    print("=== 1. Checker Test on 3 Hand-Written Responses ===")

    # Case 1: Should PASS all rules
    ex1 = {
        "key": 1,
        "prompt": "Write at least 20 words about dogs. Do not use any commas. End with: Woof!",
        "instruction_id_list": [
            "length_constraints:number_words",
            "punctuation:no_comma",
            "startend:end_checker",
        ],
        "kwargs": [
            {"relation": "at least", "num_words": 20},
            {},
            {"end_phrase": "Woof!"},
        ],
    }
    resp1 = (
        "Dogs are loyal and friendly animals that bring joy to millions of families "
        "around the world every single day and night. Woof!"
    )

    # Case 2: Partial FAIL (uses a comma, and too short, though it has 2 bullet points)
    ex2 = {
        "key": 2,
        "prompt": "Give exactly 2 bullet points about tea, with no commas, and include the word 'aroma' twice.",
        "instruction_id_list": [
            "detectable_format:number_bullet_lists",
            "punctuation:no_comma",
            "keywords:frequency",
        ],
        "kwargs": [
            {"num_bullets": 2},
            {},
            {"keyword": "aroma", "frequency": 2, "relation": "at least"},
        ],
    }
    resp2 = (
        "* Green tea has a fresh aroma, and gentle flavor.\n"
        "* Black tea is bold."
    )

    # Case 3: Loose vs Strict check (wrapped with conversational intro line + markdown bold)
    ex3 = {
        "key": 3,
        "prompt": "Respond in all lowercase English letters with a title in double angular brackets.",
        "instruction_id_list": [
            "change_case:english_lowercase",
            "detectable_format:title",
        ],
        "kwargs": [{}, {}],
    }
    resp3 = (
        "Sure! Here is your response:\n"
        "<<morning routine>>\n"
        "wake up early and drink water before starting your day."
    )

    cases = [
        ("Case 1 (All Pass)", ex1, resp1),
        ("Case 2 (Partial Fail)", ex2, resp2),
        ("Case 3 (Strict Fail / Loose Partial)", ex3, resp3),
    ]

    for label, example, response in cases:
        res = checker.check_response(example, response)
        print(f"\n[{label}]")
        print(f"  Strict all pass: {res['strict_follow_all']} | Per-rule: {res['strict_follow_list']}")
        print(f"  Loose  all pass: {res['loose_follow_all']} | Per-rule: {res['loose_follow_list']}")
        for inst_id, passed, desc in zip(
            res["instruction_id_list"], res["strict_follow_list"], res["all_descriptions"]
        ):
            status = "PASS" if passed else "FAIL"
            print(f"    - [{status}] {inst_id}: {desc}")

    # Assert expected outcomes
    r1 = checker.check_response(ex1, resp1)
    assert r1["strict_follow_all"] is True, "Case 1 should pass all rules!"

    r2 = checker.check_response(ex2, resp2)
    assert r2["strict_follow_list"] == [True, False, False], f"Unexpected Case 2: {r2['strict_follow_list']}"

    r3 = checker.check_response(ex3, resp3)
    assert r3["strict_follow_all"] is False, "Case 3 strict should fail due to uppercase 'Sure! Here'"
    assert r3["loose_follow_all"] is True, "Case 3 loose should pass after removing first line"
    print("\n[OK] All 3 hand-written checker assertions passed!")


def test_dataset_and_descriptions() -> None:
    """Verify google/IFEval loads deterministically and all 541 rows build descriptions."""
    print("\n=== 2. Dataset & Full 541-Row Description Check ===")
    sub10 = data.load_ifeval_subset(n=10, seed=42)
    sub100 = data.load_ifeval_subset(n=100, seed=42)
    assert len(sub10) == 10
    assert len(sub100) == 100
    assert [x["key"] for x in sub10] == [x["key"] for x in sub100[:10]]
    print(f"Loaded deterministic subsets: n=10 is exact prefix of n=100 (first key={sub10[0]['key']}).")

    all_rows = data.load_ifeval_subset(n=541, seed=42)
    total_rules = 0
    for row in all_rows:
        for inst_id, kw in zip(row["instruction_id_list"], row["kwargs"]):
            desc = checker.build_instruction_description(inst_id, kw, prompt=row["prompt"])
            assert isinstance(desc, str) and len(desc.strip()) > 0
            total_rules += 1
    print(f"[OK] Built concrete descriptions for all {total_rules} instructions across {len(all_rows)} prompts.")


def test_llm_wrapper_and_cache() -> None:
    """Test LLM cache hit/miss, zero-call rerun, and token estimation fallback."""
    print("\n=== 3. LLM Wrapper & SQLite Cache Test (Mocked API) ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_cache.db")
        env_overrides = {
            "LLM_PROVIDER": "gemini",
            "GEMINI_API_KEY": "dummy-key-for-unit-test",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "LLM_CACHE_DB": db_path,
            "LLM_SLEEP_SECONDS": "0",
        }

        fake_api_calls = 0

        def fake_gemini(prompt: str, temperature: float, cfg: dict) -> dict:
            nonlocal fake_api_calls
            fake_api_calls += 1
            text = f"Mock reply #{fake_api_calls} (temp={temperature})"
            # Intentionally test fallback token estimation when usage is missing
            return {
                "text": text,
                "prompt_tokens": llm._estimate_tokens(prompt),
                "completion_tokens": llm._estimate_tokens(text),
                "total_tokens": llm._estimate_tokens(prompt) + llm._estimate_tokens(text),
                "tokens_estimated": True,
                "cached": False,
                "provider": cfg["provider"],
                "model": cfg["model"],
            }

        with patch.dict(os.environ, env_overrides, clear=False), patch.object(
            llm, "_call_gemini", side_effect=fake_gemini
        ):
            llm.reset_live_call_count()
            res1 = llm.llm("Hello world", temperature=0.0, sample_index=0)
            res2 = llm.llm("Hello world", temperature=0.0, sample_index=0)  # cache hit!
            res3 = llm.llm("Hello world", temperature=0.7, sample_index=1)  # different temp/sample

            assert res1["cached"] is False
            assert res2["cached"] is True
            assert res1["text"] == res2["text"]
            assert res3["cached"] is False
            assert res3["text"] != res1["text"]
            assert fake_api_calls == 2
            assert llm.get_live_call_count() == 2
            stats = llm.get_cache_stats(db_path)
            assert stats["entries"] == 2

    print("[OK] Cache hit returned 0 live calls; different temp/sample_index missed cleanly.")


if __name__ == "__main__":
    test_checker_three_handwritten_responses()
    test_dataset_and_descriptions()
    test_llm_wrapper_and_cache()
    print("\nALL STAGE 1 CHECKS PASSED!")
