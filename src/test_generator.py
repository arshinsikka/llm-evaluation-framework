"""Synthetic test case generation using an LLM backend (DeepSeek by default).

Usage::

    import asyncio
    from src.test_generator import TestCaseGenerator

    generator = TestCaseGenerator()
    test_cases = asyncio.run(generator.generate(
        task_type="summarization",
        task_description="Summarize lecture recordings",
        num_tests=20,
        difficulty_distribution={"easy": 0.3, "medium": 0.5, "hard": 0.2},
    ))
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any, Dict, List, Optional

import aiohttp
from dotenv import load_dotenv

from src.logger import get_logger
from src.models.test_case import TestCase

load_dotenv()

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
_DEFAULT_MODEL = "deepseek-chat"
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=120)

# How many test cases to request in a single LLM call.
# Smaller batches = better JSON reliability; larger = fewer API round-trips.
_BATCH_SIZE = 5

# Seconds to wait before retrying after a rate-limit (429) response.
_RATE_LIMIT_BACKOFF = 10

SUPPORTED_TASK_TYPES = {
    "summarization",
    "qa",
    "classification",
    "ranking",
    "decision_analysis",
}

# ---------------------------------------------------------------------------
# Per-task-type prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are an expert dataset creator for LLM evaluation benchmarks. "
    "Your job is to generate realistic, diverse, high-quality test cases. "
    "Always respond with valid JSON only — no markdown fences, no commentary."
)

_TASK_INSTRUCTIONS: Dict[str, str] = {
    "summarization": (
        "Generate {n} summarization test cases for the following task: {task_description}.\n"
        "For EACH test case produce a JSON object with these exact keys:\n"
        '  "input":           a realistic passage to be summarised (vary domain, length, style)\n'
        '  "expected_output": a concise, accurate gold-standard summary\n'
        '  "difficulty":      one of "easy" | "medium" | "hard"\n'
        '  "tags":            list of relevant subject/domain tags\n'
        "\nDifficulty guide:\n"
        "  easy   – short passage, clear main point, minimal jargon\n"
        "  medium – moderate length, mixed topics, some domain vocabulary\n"
        "  hard   – long/dense passage, multiple interleaved themes, technical content\n"
        "\nReturn a JSON array of exactly {n} objects. Nothing else."
    ),
    "qa": (
        "Generate {n} question-answering test cases for: {task_description}.\n"
        "For EACH test case produce a JSON object:\n"
        '  "input":           a clear, specific question\n'
        '  "expected_output": the correct, concise answer\n'
        '  "context":         (optional) background passage needed to answer\n'
        '  "difficulty":      "easy" | "medium" | "hard"\n'
        '  "tags":            list of topic tags\n'
        "\nDifficulty guide:\n"
        "  easy   – factual recall, single unambiguous answer\n"
        "  medium – requires reasoning over 2-3 facts\n"
        "  hard   – multi-step reasoning, ambiguous phrasing, or rare knowledge\n"
        "\nReturn a JSON array of exactly {n} objects. Nothing else."
    ),
    "classification": (
        "Generate {n} classification test cases for: {task_description}.\n"
        "For EACH test case produce a JSON object:\n"
        '  "input":           the text to classify\n'
        '  "expected_output": the correct class label (a single string)\n'
        '  "difficulty":      "easy" | "medium" | "hard"\n'
        '  "tags":            list of relevant tags\n'
        "\nDifficulty guide:\n"
        "  easy   – clearly belongs to one class, no ambiguity\n"
        "  medium – overlapping features with a neighbouring class\n"
        "  hard   – boundary case, requires nuanced judgement\n"
        "\nReturn a JSON array of exactly {n} objects. Nothing else."
    ),
    "ranking": (
        "Generate {n} ranking test cases for: {task_description}.\n"
        "For EACH test case produce a JSON object:\n"
        '  "input":           a query or criteria description\n'
        '  "expected_output": the correct ranked list as a JSON-encoded string '
        '                     (e.g. \'["item_a", "item_b", "item_c"]\')\n'
        '  "difficulty":      "easy" | "medium" | "hard"\n'
        '  "tags":            list of relevant tags\n'
        "\nDifficulty guide:\n"
        "  easy   – clear preference ordering, few items\n"
        "  medium – several items with partially overlapping qualities\n"
        "  hard   – many items, subtle trade-offs, context-dependent ordering\n"
        "\nReturn a JSON array of exactly {n} objects. Nothing else."
    ),
    "decision_analysis": (
        "Generate {n} decision-analysis test cases for: {task_description}.\n"
        "For EACH test case produce a JSON object:\n"
        '  "input":           a scenario describing the decision to be made\n'
        '  "expected_output": the recommended decision with brief justification\n'
        '  "difficulty":      "easy" | "medium" | "hard"\n'
        '  "tags":            list of relevant tags\n'
        "\nDifficulty guide:\n"
        "  easy   – single clear best option, no significant trade-offs\n"
        "  medium – two viable options requiring weighing of pros and cons\n"
        "  hard   – high-stakes, conflicting objectives, incomplete information\n"
        "\nReturn a JSON array of exactly {n} objects. Nothing else."
    ),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _distribute(total: int, distribution: Dict[str, float]) -> Dict[str, int]:
    """Convert fractional distribution to integer counts that sum to *total*."""
    raw = {k: v * total for k, v in distribution.items()}
    counts = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(counts.values())
    # Distribute leftover by largest fractional parts.
    for key in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True):
        if remainder <= 0:
            break
        counts[key] += 1
        remainder -= 1
    return counts


def _parse_json_array(text: str) -> List[Dict[str, Any]]:
    """Best-effort extraction of a JSON array from an LLM response string."""
    text = text.strip()
    # Strip accidental markdown fences.
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines if not line.startswith("```")
        ).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON array found in response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def _make_test_case(
    raw: Dict[str, Any],
    task_type: str,
    idx: int,
) -> Optional[TestCase]:
    """Convert a raw dict from the LLM into a validated TestCase, or None on error."""
    try:
        tags: List[str] = list(raw.get("tags") or [])
        if task_type not in tags:
            tags.insert(0, task_type)

        return TestCase(
            id=f"{task_type}-{idx:04d}-{uuid.uuid4().hex[:6]}",
            input=str(raw["input"]).strip(),
            expected_output=str(raw["expected_output"]).strip(),
            difficulty=str(raw.get("difficulty", "medium")).strip().lower(),
            context=raw.get("context") or None,
            tags=tags,
            source="generated",
        )
    except (KeyError, ValueError) as exc:
        log.warning("Skipping malformed test case from LLM: %s — %s", raw, exc)
        return None


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class TestCaseGenerator:
    """Generate synthetic test cases via the DeepSeek chat API.

    Args:
        api_key:    DeepSeek API key. Falls back to ``DEEPSEEK_API_KEY`` env var.
        model:      Model identifier. Defaults to ``deepseek-chat``.
        base_url:   API base URL. Defaults to the public DeepSeek endpoint.
        max_retries: Maximum retry attempts on transient / rate-limit errors.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEEPSEEK_BASE_URL,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or ""
        if not self._api_key:
            raise EnvironmentError(
                "DeepSeek API key not found. Set DEEPSEEK_API_KEY in your .env file "
                "or pass api_key= to TestCaseGenerator()."
            )
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(
        self,
        task_type: str,
        task_description: str,
        num_tests: int = 20,
        difficulty_distribution: Optional[Dict[str, float]] = None,
    ) -> List[TestCase]:
        """Generate *num_tests* test cases for the given task.

        Args:
            task_type:               One of the supported task types.
            task_description:        Plain-language description of what to evaluate.
            num_tests:               Total number of test cases to generate.
            difficulty_distribution: Fraction per difficulty tier.
                                     Defaults to ``{"easy": 0.33, "medium": 0.34, "hard": 0.33}``.

        Returns:
            A list of validated :class:`~src.models.test_case.TestCase` objects.

        Raises:
            ValueError: If *task_type* is not supported or distribution is invalid.
            EnvironmentError: If the API key is missing.
            RuntimeError: If the API returns an unrecoverable error.
        """
        if task_type not in SUPPORTED_TASK_TYPES:
            raise ValueError(
                f"Unsupported task_type '{task_type}'. "
                f"Choose from: {sorted(SUPPORTED_TASK_TYPES)}."
            )
        if num_tests < 1:
            raise ValueError("num_tests must be >= 1.")

        dist = difficulty_distribution or {"easy": 0.33, "medium": 0.34, "hard": 0.33}
        self._validate_distribution(dist)
        counts = _distribute(num_tests, dist)

        log.info(
            "Generating %d test cases | task=%s | distribution=%s",
            num_tests,
            task_type,
            counts,
        )

        all_cases: List[TestCase] = []
        global_idx = 0

        async with aiohttp.ClientSession(timeout=_REQUEST_TIMEOUT) as session:
            for difficulty, count in counts.items():
                if count == 0:
                    continue
                cases = await self._generate_for_difficulty(
                    session=session,
                    task_type=task_type,
                    task_description=task_description,
                    difficulty=difficulty,
                    count=count,
                    start_idx=global_idx,
                )
                all_cases.extend(cases)
                global_idx += len(cases)

        log.info("Generated %d / %d test cases successfully.", len(all_cases), num_tests)
        return all_cases

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _generate_for_difficulty(
        self,
        session: aiohttp.ClientSession,
        task_type: str,
        task_description: str,
        difficulty: str,
        count: int,
        start_idx: int,
    ) -> List[TestCase]:
        """Request *count* cases of a specific *difficulty* in batches."""
        results: List[TestCase] = []
        remaining = count
        batch_idx = start_idx

        while remaining > 0:
            batch_n = min(remaining, _BATCH_SIZE)
            raw_items = await self._call_api_with_retry(
                session=session,
                task_type=task_type,
                task_description=task_description,
                difficulty=difficulty,
                n=batch_n,
            )
            for raw in raw_items:
                tc = _make_test_case(raw, task_type, batch_idx)
                if tc is not None:
                    results.append(tc)
                    batch_idx += 1
            remaining -= batch_n

        return results

    async def _call_api_with_retry(
        self,
        session: aiohttp.ClientSession,
        task_type: str,
        task_description: str,
        difficulty: str,
        n: int,
    ) -> List[Dict[str, Any]]:
        """Call the DeepSeek chat completions endpoint with exponential back-off."""
        template = _TASK_INSTRUCTIONS[task_type]
        user_prompt = template.format(
            n=n,
            task_description=task_description,
        )
        # Inject difficulty constraint so the LLM doesn't mix levels in one batch.
        user_prompt += (
            f'\n\nIMPORTANT: Every test case in this batch must have difficulty = "{difficulty}".'
        )

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.9,  # Higher for diversity
            "max_tokens": 4096,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Optional[Exception] = None

        for attempt in range(1, self._max_retries + 1):
            try:
                async with session.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                ) as resp:
                    if resp.status == 429:
                        wait = _RATE_LIMIT_BACKOFF * attempt
                        log.warning(
                            "Rate limited (attempt %d/%d). Waiting %ds…",
                            attempt,
                            self._max_retries,
                            wait,
                        )
                        await asyncio.sleep(wait)
                        continue

                    if resp.status >= 500:
                        body = await resp.text()
                        log.warning(
                            "Server error %d (attempt %d/%d): %s",
                            resp.status,
                            attempt,
                            self._max_retries,
                            body[:200],
                        )
                        await asyncio.sleep(2 ** attempt)
                        continue

                    if resp.status != 200:
                        body = await resp.text()
                        raise RuntimeError(
                            f"DeepSeek API returned {resp.status}: {body[:400]}"
                        )

                    data = await resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return _parse_json_array(content)

            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_exc = exc
                wait = 2 ** attempt
                log.warning(
                    "Network error (attempt %d/%d): %s. Retrying in %ds…",
                    attempt,
                    self._max_retries,
                    exc,
                    wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"All {self._max_retries} attempts failed for task_type='{task_type}' "
            f"difficulty='{difficulty}'."
        ) from last_exc

    @staticmethod
    def _validate_distribution(dist: Dict[str, float]) -> None:
        valid_keys = {"easy", "medium", "hard"}
        unknown = set(dist) - valid_keys
        if unknown:
            raise ValueError(
                f"Unknown difficulty keys: {unknown}. Must be subset of {valid_keys}."
            )
        total = sum(dist.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(
                f"difficulty_distribution must sum to 1.0, got {total:.4f}."
            )
