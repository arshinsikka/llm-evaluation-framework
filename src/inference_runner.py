"""Run test cases against multiple LLM providers in parallel and collect results.

Usage::

    import asyncio
    from src.inference_runner import InferenceRunner
    from src.config_loader import load_config

    config = load_config("examples/lecture_summarization/config.yaml")
    runner = InferenceRunner()
    results = asyncio.run(runner.run_evaluation(
        test_cases=test_cases,
        models=config.models,
        task_type="summarization",
    ))
    # results[test_case_id][model_id] -> InferenceResult
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Optional

import aiohttp
import tiktoken
from tqdm.asyncio import tqdm

from src.config_loader import ModelConfig
from src.logger import get_logger
from src.models.results import InferenceResult
from src.models.test_case import TestCase

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pricing table  (USD per 1 000 000 tokens)
# ---------------------------------------------------------------------------
# fmt: off
_COST_TABLE: Dict[str, Dict[str, float]] = {
    # DeepSeek
    "deepseek-chat":              {"input": 0.14,   "output": 0.28},
    "deepseek-coder":             {"input": 0.14,   "output": 0.28},
    # OpenAI
    "gpt-4o":                     {"input": 2.50,   "output": 10.00},
    "gpt-4o-mini":                {"input": 0.15,   "output": 0.60},
    "gpt-4-turbo":                {"input": 10.00,  "output": 30.00},
    "gpt-3.5-turbo":              {"input": 0.50,   "output": 1.50},
}
# fmt: on

_DEFAULT_COST = {"input": 1.00, "output": 1.00}  # fallback when model not in table

# ---------------------------------------------------------------------------
# Prompt templates per task type
# ---------------------------------------------------------------------------

_SYSTEM_PROMPTS: Dict[str, str] = {
    "summarization": (
        "You are an expert summarizer. Produce a concise, accurate summary that "
        "captures all key points. Do not add information not present in the source."
    ),
    "qa": (
        "You are a knowledgeable assistant. Answer the question accurately and concisely. "
        "If context is provided, base your answer on it."
    ),
    "classification": (
        "You are a classification engine. Output only the class label — no explanation, "
        "no punctuation, just the label."
    ),
    "ranking": (
        "You are a ranking engine. Output only a JSON array of the items in ranked order "
        "from best to worst. No explanation."
    ),
    "decision_analysis": (
        "You are a decision analyst. Provide a clear recommendation with brief justification. "
        "Be structured and concise."
    ),
    "generation": (
        "You are a creative writing assistant. Follow the instructions and produce "
        "high-quality output."
    ),
    "reasoning": (
        "You are a logical reasoning engine. Think step-by-step and provide your final answer."
    ),
    "code": (
        "You are an expert software engineer. Produce correct, clean, well-commented code. "
        "Output only the code unless asked otherwise."
    ),
}

_DEFAULT_SYSTEM = "You are a helpful assistant. Answer the user's request accurately and concisely."


def _build_messages(
    test_case: TestCase,
    task_type: str,
) -> List[Dict[str, str]]:
    """Construct the messages list for a chat completion call."""
    system = _SYSTEM_PROMPTS.get(task_type, _DEFAULT_SYSTEM)
    user_content = test_case.input
    if test_case.context:
        user_content = f"Context:\n{test_case.context}\n\n{user_content}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

def _count_tokens_tiktoken(text: str, model: str) -> int:
    """Use tiktoken when available; fall back to a rough word-based estimate."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            return max(1, len(text.split()))
    return len(enc.encode(text))


def _estimate_tokens(text: str) -> int:
    """Provider-agnostic token estimate (~4 chars per token)."""
    return max(1, len(text) // 4)


def _count_tokens(text: str, provider: str, model_name: str) -> int:
    if provider == "openai":
        return _count_tokens_tiktoken(text, model_name)
    return _estimate_tokens(text)


# ---------------------------------------------------------------------------
# Cost calculation
# ---------------------------------------------------------------------------

def _calculate_cost(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    pricing = _COST_TABLE.get(model_name, _DEFAULT_COST)
    cost = (
        prompt_tokens * pricing["input"] / 1_000_000
        + completion_tokens * pricing["output"] / 1_000_000
    )
    return round(cost, 8)


# ---------------------------------------------------------------------------
# Per-provider API callers
# ---------------------------------------------------------------------------

_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=120)
_RATE_LIMIT_BACKOFF = 10   # seconds per retry on 429
_MAX_RETRIES = 3


async def _call_openai_compatible(
    session: aiohttp.ClientSession,
    model: ModelConfig,
    messages: List[Dict[str, str]],
) -> tuple[str, int, int]:
    """Call any OpenAI-compatible chat completions endpoint.

    Returns:
        (output_text, prompt_tokens, completion_tokens)
    """
    base = (model.base_url or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    payload = {
        "model": model.model_name,
        "messages": messages,
        "temperature": model.temperature,
        "max_tokens": model.max_tokens,
        **model.extra_params,
    }
    headers = {
        "Authorization": f"Bearer {model.api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, _MAX_RETRIES + 1):
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status == 429:
                wait = _RATE_LIMIT_BACKOFF * attempt
                log.warning("Rate limited on %s (attempt %d). Waiting %ds.", model.id, attempt, wait)
                await asyncio.sleep(wait)
                continue
            if resp.status >= 500:
                wait = 2 ** attempt
                log.warning("Server error %d on %s (attempt %d). Retrying in %ds.", resp.status, model.id, attempt, wait)
                await asyncio.sleep(wait)
                continue
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"{model.provider} API error {resp.status}: {body[:400]}")

            data = await resp.json()
            choice = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return (
                choice,
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )

    raise RuntimeError(f"All {_MAX_RETRIES} attempts failed for model '{model.id}'.")


async def _dispatch(
    session: aiohttp.ClientSession,
    model: ModelConfig,
    messages: List[Dict[str, str]],
) -> tuple[str, int, int]:
    """Route to the correct API caller based on provider."""
    # openai and deepseek both use the OpenAI-compatible wire format
    return await _call_openai_compatible(session, model, messages)


# ---------------------------------------------------------------------------
# InferenceRunner
# ---------------------------------------------------------------------------

# Max concurrent requests *per model* to avoid overwhelming a single provider.
_CONCURRENCY_PER_MODEL = 5


class InferenceRunner:
    """Run test cases against one or more LLM models and collect InferenceResults.

    Args:
        concurrency: Max simultaneous requests per model (default 5).
        max_retries: Retry budget for transient errors (default 3).
    """

    def __init__(
        self,
        concurrency: int = _CONCURRENCY_PER_MODEL,
        max_retries: int = _MAX_RETRIES,
    ) -> None:
        self._concurrency = concurrency
        self._max_retries = max_retries

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_evaluation(
        self,
        test_cases: List[TestCase],
        models: List[ModelConfig],
        task_type: str = "qa",
    ) -> Dict[str, Dict[str, InferenceResult]]:
        """Run every test case against every model.

        Args:
            test_cases: Cases to evaluate.
            models:     Model configurations to run against.
            task_type:  Used to select the system prompt and format context.

        Returns:
            Nested dict ``results[test_case_id][model_id] = InferenceResult``.
        """
        if not test_cases:
            raise ValueError("test_cases must not be empty.")
        if not models:
            raise ValueError("models must not be empty.")

        # Warn early about missing keys rather than discovering mid-run.
        for m in models:
            if m.missing_api_key():
                log.warning(
                    "Model '%s' (%s): API key not set — calls will fail.", m.id, m.provider
                )

        results: Dict[str, Dict[str, InferenceResult]] = {
            tc.id: {} for tc in test_cases
        }

        total = len(test_cases) * len(models)
        log.info(
            "Starting evaluation: %d test cases × %d models = %d calls.",
            len(test_cases), len(models), total,
        )

        async with aiohttp.ClientSession(timeout=_REQUEST_TIMEOUT) as session:
            # One semaphore per model keeps per-provider concurrency bounded.
            semaphores = {m.id: asyncio.Semaphore(self._concurrency) for m in models}

            tasks = [
                self._run_one(session, tc, model, task_type, semaphores[model.id])
                for tc in test_cases
                for model in models
            ]

            with tqdm(total=total, desc="Inference", unit="call") as pbar:
                for coro in asyncio.as_completed(tasks):
                    result = await coro
                    results[result.test_case_id][result.model_id] = result
                    pbar.update(1)
                    status = "✓" if result.error is None else "✗"
                    pbar.set_postfix_str(
                        f"{status} {result.model_id} | {result.latency_ms:.0f}ms"
                    )

        self._log_summary(results, models)
        return results

    async def call_model(
        self,
        test_case: TestCase,
        model_id: str,
        task_type: str = "qa",
        model_config: Optional[ModelConfig] = None,
    ) -> InferenceResult:
        """Run a single test case against one model by its string ID.

        Looks up the model from a provided :class:`ModelConfig`, or builds a
        minimal DeepSeek config when only a model_id string is supplied.

        Args:
            test_case:    The test case to run.
            model_id:     Logical model ID (e.g. ``'deepseek'``).
            task_type:    Task type used to select the system prompt.
            model_config: Optional pre-built :class:`ModelConfig`. When omitted,
                          a default DeepSeek config is constructed from the env.

        Returns:
            A single :class:`InferenceResult`.
        """
        if model_config is None:
                    # Build a sensible default for the most common quick-test scenario.
                    provider_defaults: Dict[str, Dict] = {
                        "deepseek":  {"provider": "deepseek",  "model_name": "deepseek-chat"},
                        "openai":    {"provider": "openai",    "model_name": "gpt-4o"},
                    }
                    defaults = provider_defaults.get(
                        model_id,
                        {"provider": "deepseek", "model_name": "deepseek-chat"},
                    )
                    model_config = ModelConfig(id=model_id, **defaults)

        semaphore = asyncio.Semaphore(1)
        async with aiohttp.ClientSession(timeout=_REQUEST_TIMEOUT) as session:
            return await self._run_one(session, test_case, model_config, task_type, semaphore)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run_one(
        self,
        session: aiohttp.ClientSession,
        test_case: TestCase,
        model: ModelConfig,
        task_type: str,
        semaphore: asyncio.Semaphore,
    ) -> InferenceResult:
        """Execute a single (test_case, model) pair under the semaphore."""
        messages = _build_messages(test_case, task_type)
        prompt_text = " ".join(m["content"] for m in messages)

        async with semaphore:
            t_start = time.perf_counter()
            try:
                output, prompt_tokens, completion_tokens = await _dispatch(
                    session, model, messages
                )
                latency_ms = (time.perf_counter() - t_start) * 1000

                # Use API-reported token counts when available; fall back to estimates.
                if prompt_tokens == 0:
                    prompt_tokens = _count_tokens(prompt_text, model.provider, model.model_name)
                if completion_tokens == 0:
                    completion_tokens = _count_tokens(output, model.provider, model.model_name)

                cost = _calculate_cost(model.model_name, prompt_tokens, completion_tokens)

                log.debug(
                    "OK  %s / %s | %.1fms | %d+%d tok | $%.6f",
                    test_case.id, model.id,
                    latency_ms, prompt_tokens, completion_tokens, cost,
                )

                return InferenceResult(
                    test_case_id=test_case.id,
                    model_id=model.id,
                    output=output.strip(),
                    latency_ms=round(latency_ms, 3),
                    tokens_used=prompt_tokens + completion_tokens,
                    cost_usd=cost,
                    error=None,
                )

            except Exception as exc:  # noqa: BLE001
                latency_ms = (time.perf_counter() - t_start) * 1000
                error_msg = str(exc)
                log.error(
                    "FAIL %s / %s | %.1fms | %s",
                    test_case.id, model.id, latency_ms, error_msg,
                )
                return InferenceResult(
                    test_case_id=test_case.id,
                    model_id=model.id,
                    output="",
                    latency_ms=round(latency_ms, 3),
                    tokens_used=0,
                    cost_usd=0.0,
                    error=error_msg,
                )

    @staticmethod
    def _log_summary(
        results: Dict[str, Dict[str, InferenceResult]],
        models: List[ModelConfig],
    ) -> None:
        """Emit per-model summary statistics after a run."""
        for model in models:
            model_results: List[InferenceResult] = [
                r[model.id]
                for r in results.values()
                if model.id in r
            ]
            if not model_results:
                continue

            successes = [r for r in model_results if r.error is None]
            failures = len(model_results) - len(successes)

            avg_latency: Optional[float] = None
            total_cost = 0.0
            total_tokens = 0

            if successes:
                avg_latency = sum(r.latency_ms for r in successes) / len(successes)
                total_cost = sum(r.cost_usd for r in successes)
                total_tokens = sum(r.tokens_used for r in successes)

            log.info(
                "Model %-30s | success=%d fail=%d | avg_latency=%.0fms "
                "| tokens=%d | cost=$%.4f",
                model.id,
                len(successes),
                failures,
                avg_latency or 0.0,
                total_tokens,
                total_cost,
            )
