"""Single LLM wrapper with disk SQLite cache, token accounting, and backoff."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

# Load environment variables from .env (if present) without clobbering shell env.
load_dotenv(override=False)

_CACHE_LOCK = threading.Lock()
_CALL_COUNT_LOCK = threading.Lock()
_LIVE_CALL_COUNT = 0

_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_DEFAULT_OPENAI_MODEL = "llama-3.3-70b-versatile"


def _get_config() -> dict[str, Any]:
    """Read current LLM configuration from environment variables."""
    load_dotenv(override=False)
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in {"gemini", "openai_compat"}:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider!r}. Expected 'gemini' or 'openai_compat'."
        )

    if provider == "gemini":
        model = os.getenv("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL).strip()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        base_url = ""
    else:
        model = os.getenv("LLM_MODEL", _DEFAULT_OPENAI_MODEL).strip()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip()

    sleep_seconds = float(os.getenv("LLM_SLEEP_SECONDS", "0.5"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "5"))
    cache_db = os.getenv("LLM_CACHE_DB", "llm_cache.db").strip() or "llm_cache.db"

    return {
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
        "sleep_seconds": max(0.0, sleep_seconds),
        "max_retries": max(1, max_retries),
        "cache_db": cache_db,
    }


def get_provider_info() -> dict[str, Any]:
    """Return active provider/model settings (without exposing API keys)."""
    cfg = _get_config()
    return {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "base_url": cfg["base_url"],
        "cache_db": cfg["cache_db"],
        "sleep_seconds": cfg["sleep_seconds"],
        "max_retries": cfg["max_retries"],
    }


def get_live_call_count() -> int:
    """Return number of live (uncached) API calls made in this process."""
    with _CALL_COUNT_LOCK:
        return _LIVE_CALL_COUNT


def reset_live_call_count() -> None:
    """Reset the live API call counter to zero."""
    global _LIVE_CALL_COUNT
    with _CALL_COUNT_LOCK:
        _LIVE_CALL_COUNT = 0


def _increment_live_call_count() -> int:
    global _LIVE_CALL_COUNT
    with _CALL_COUNT_LOCK:
        _LIVE_CALL_COUNT += 1
        return _LIVE_CALL_COUNT


def _init_cache_db(db_path: str) -> sqlite3.Connection:
    """Open SQLite cache connection and ensure schema exists."""
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_cache (
            cache_key TEXT PRIMARY KEY,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            temperature REAL NOT NULL,
            sample_index INTEGER NOT NULL,
            prompt TEXT NOT NULL,
            response_text TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL,
            completion_tokens INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL,
            tokens_estimated INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def make_cache_key(
    provider: str,
    model: str,
    prompt: str,
    temperature: float,
    sample_index: int = 0,
) -> str:
    """Create a deterministic SHA-256 cache key for an LLM request."""
    payload = json.dumps(
        [provider, model, prompt, float(temperature), int(sample_index)],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _lookup_cache(db_path: str, cache_key: str) -> dict[str, Any] | None:
    """Fetch a cached response if present, else return None."""
    with _CACHE_LOCK:
        conn = _init_cache_db(db_path)
        try:
            row = conn.execute(
                """
                SELECT provider, model, response_text, prompt_tokens,
                       completion_tokens, total_tokens, tokens_estimated
                FROM llm_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        finally:
            conn.close()

    if row is None:
        return None

    return {
        "text": row[2],
        "prompt_tokens": int(row[3]),
        "completion_tokens": int(row[4]),
        "total_tokens": int(row[5]),
        "tokens_estimated": bool(row[6]),
        "cached": True,
        "provider": row[0],
        "model": row[1],
    }


def _store_cache(
    db_path: str,
    cache_key: str,
    provider: str,
    model: str,
    temperature: float,
    sample_index: int,
    prompt: str,
    result: dict[str, Any],
) -> None:
    """Persist an LLM response into the SQLite cache."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with _CACHE_LOCK:
        conn = _init_cache_db(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, provider, model, temperature, sample_index,
                    prompt, response_text, prompt_tokens, completion_tokens,
                    total_tokens, tokens_estimated, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    provider,
                    model,
                    float(temperature),
                    int(sample_index),
                    prompt,
                    result["text"],
                    int(result["prompt_tokens"]),
                    int(result["completion_tokens"]),
                    int(result["total_tokens"]),
                    1 if result["tokens_estimated"] else 0,
                    now_iso,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def get_cache_stats(db_path: str | None = None) -> dict[str, Any]:
    """Return total number of cached entries."""
    path = db_path or _get_config()["cache_db"]
    if not os.path.exists(path):
        return {"cache_db": path, "entries": 0}
    with _CACHE_LOCK:
        conn = _init_cache_db(path)
        try:
            count = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
        finally:
            conn.close()
    return {"cache_db": path, "entries": int(count)}


def _estimate_tokens(text: str) -> int:
    """Estimate token count as roughly characters / 4 when API usage is missing."""
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def _call_gemini(prompt: str, temperature: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """Call Google Gemini via google-genai SDK."""
    api_key = cfg["api_key"]
    if not api_key or api_key == "your-gemini-api-key-here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing in .env. Please add your Gemini API key to .env."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=cfg["model"],
        contents=prompt,
        config=types.GenerateContentConfig(temperature=float(temperature)),
    )
    text = getattr(response, "text", None) or ""

    usage = getattr(response, "usage_metadata", None)
    prompt_tok = getattr(usage, "prompt_token_count", None) if usage else None
    comp_tok = getattr(usage, "candidates_token_count", None) if usage else None
    total_tok = getattr(usage, "total_token_count", None) if usage else None

    if prompt_tok is not None and comp_tok is not None:
        estimated = False
        prompt_tokens = int(prompt_tok)
        completion_tokens = int(comp_tok)
        total_tokens = int(total_tok) if total_tok is not None else (prompt_tokens + completion_tokens)
    else:
        estimated = True
        prompt_tokens = _estimate_tokens(prompt)
        completion_tokens = _estimate_tokens(text)
        total_tokens = prompt_tokens + completion_tokens

    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_estimated": estimated,
        "cached": False,
        "provider": cfg["provider"],
        "model": cfg["model"],
    }


def _call_openai_compat(prompt: str, temperature: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """Call any OpenAI-compatible chat completions endpoint (Groq, Ollama, etc.)."""
    base_url = cfg["base_url"]
    if not base_url:
        raise RuntimeError(
            "LLM_BASE_URL is missing in .env for LLM_PROVIDER=openai_compat."
        )
    api_key = cfg["api_key"]
    if not api_key or api_key == "your-api-key-here":
        if "localhost" in base_url or "127.0.0.1" in base_url:
            api_key = "ollama"
        else:
            raise RuntimeError(
                "LLM_API_KEY is missing in .env for LLM_PROVIDER=openai_compat."
            )

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=600.0)
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    response = client.chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=float(temperature),
        max_tokens=max_tokens,
    )
    text = ""
    if response.choices and response.choices[0].message:
        text = response.choices[0].message.content or ""

    usage = getattr(response, "usage", None)
    prompt_tok = getattr(usage, "prompt_tokens", None) if usage else None
    comp_tok = getattr(usage, "completion_tokens", None) if usage else None
    total_tok = getattr(usage, "total_tokens", None) if usage else None

    if prompt_tok is not None and comp_tok is not None:
        estimated = False
        prompt_tokens = int(prompt_tok)
        completion_tokens = int(comp_tok)
        total_tokens = int(total_tok) if total_tok is not None else (prompt_tokens + completion_tokens)
    else:
        estimated = True
        prompt_tokens = _estimate_tokens(prompt)
        completion_tokens = _estimate_tokens(text)
        total_tokens = prompt_tokens + completion_tokens

    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_estimated": estimated,
        "cached": False,
        "provider": cfg["provider"],
        "model": cfg["model"],
    }


def _is_non_retryable_config_error(exc: Exception) -> bool:
    """Return True for obvious local config/auth errors that retrying will not fix."""
    if isinstance(exc, (ValueError, RuntimeError)):
        return True
    msg = str(exc).lower()
    # Do not retry invalid API key or billing/permission errors.
    if "permission_denied" in msg or "403" in msg or "401" in msg:
        return True
    if "api_key" in msg and ("invalid" in msg or "missing" in msg):
        return True
    return False


def _compute_backoff(exc: Exception, attempt: int) -> float:
    """Compute retry wait seconds, respecting rate-limit hints when present."""
    msg = str(exc)
    lower = msg.lower()
    # Check for explicit retry delay hints like 'retry in 32s' or 'retryDelay': '30s'
    import re
    m = re.search(r"retry\s*(?:in|after|delay['\"]?\s*[:=]\s*['\"]?)\s*(\d+(?:\.\d+)?)\s*s", lower)
    if m:
        return float(m.group(1)) + random.uniform(0.5, 1.5)
    if "429" in lower or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
        return min(65.0, (2 ** attempt) * 5.0 + random.uniform(0.5, 2.0))
    return min(30.0, (2 ** attempt) * 1.5 + random.uniform(0.1, 0.8))


def llm(prompt: str, temperature: float = 0.0, sample_index: int = 0) -> dict[str, Any]:
    """Call the configured LLM (with disk cache, retries, backoff, and sleep).

    Args:
        prompt: Input prompt string.
        temperature: Sampling temperature (e.g. 0.0 or 0.7).
        sample_index: Index to distinguish multiple samples of the same prompt.

    Returns:
        Dict with text, prompt_tokens, completion_tokens, total_tokens,
        tokens_estimated, cached, provider, and model.
    """
    cfg = _get_config()
    cache_key = make_cache_key(
        provider=cfg["provider"],
        model=cfg["model"],
        prompt=prompt,
        temperature=temperature,
        sample_index=sample_index,
    )

    cached_result = _lookup_cache(cfg["cache_db"], cache_key)
    if cached_result is not None:
        return cached_result

    last_error: Exception | None = None
    for attempt in range(cfg["max_retries"]):
        try:
            if cfg["provider"] == "gemini":
                result = _call_gemini(prompt, temperature, cfg)
            else:
                result = _call_openai_compat(prompt, temperature, cfg)

            _increment_live_call_count()
            _store_cache(
                db_path=cfg["cache_db"],
                cache_key=cache_key,
                provider=cfg["provider"],
                model=cfg["model"],
                temperature=temperature,
                sample_index=sample_index,
                prompt=prompt,
                result=result,
            )

            if cfg["sleep_seconds"] > 0:
                time.sleep(cfg["sleep_seconds"])
            return result

        except Exception as exc:
            last_error = exc
            if _is_non_retryable_config_error(exc) or attempt == cfg["max_retries"] - 1:
                raise
            # Exponential backoff with small random jitter (longer on rate limits).
            backoff = _compute_backoff(exc, attempt)
            time.sleep(backoff)

    raise RuntimeError(f"LLM call failed after {cfg['max_retries']} retries: {last_error}")
