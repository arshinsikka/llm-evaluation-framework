"""Load and validate YAML configuration files for the LLM evaluation framework."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

load_dotenv()

# ---------------------------------------------------------------------------
# Supported literals
# ---------------------------------------------------------------------------

Provider = Literal["openai", "deepseek"]
EmbeddingModel = Literal["openai", "sentence-transformers"]
TaskType = Literal[
    "qa", "summarization", "classification", "generation", "reasoning", "code",
    "ranking", "decision_analysis", "custom"
]
Metric = Literal[
    "semantic_similarity",
    "rouge1",
    "rouge2",
    "rougeL",
    "hallucination_detected",
    "toxicity_score",
    "relevance_score",
    "completeness_score",
]
GenerationStrategy = Literal["llm_generated", "manual", "mixed"]

# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

_PROVIDER_KEY_MAP: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}

_PROVIDER_BASE_URLS: Dict[str, str] = {
    "deepseek": "https://api.deepseek.com/v1",
}

class ModelConfig(BaseModel):
    """Configuration for a single LLM to be evaluated.

    Attributes:
        id: Unique identifier used throughout results and reports.
        provider: API provider backing this model.
        model_name: Exact model string passed to the provider API.
        temperature: Sampling temperature (0–2).
        max_tokens: Maximum tokens in the completion.
        base_url: Override the provider's default base URL.
        extra_params: Any additional kwargs forwarded to the API call.
    """

    model_config = ConfigDict(protected_namespaces=())

    id: str
    provider: Provider
    model_name: str
    temperature: float = 0.0
    max_tokens: int = 1024
    base_url: Optional[str] = None
    extra_params: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("temperature")
    @classmethod
    def _validate_temperature(cls, v: float) -> float:
        if not (0.0 <= v <= 2.0):
            raise ValueError(f"temperature must be in [0, 2], got {v}.")
        return v

    @field_validator("max_tokens")
    @classmethod
    def _validate_max_tokens(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"max_tokens must be >= 1, got {v}.")
        return v

    @model_validator(mode="after")
    def _resolve_base_url(self) -> "ModelConfig":
        if self.base_url is None and self.provider in _PROVIDER_BASE_URLS:
            self.base_url = _PROVIDER_BASE_URLS[self.provider]
        return self

    @property
    def api_key(self) -> Optional[str]:
        """Resolve the API key from the environment at call time."""
        env_var = _PROVIDER_KEY_MAP.get(self.provider)
        return os.getenv(env_var) if env_var else None

    def missing_api_key(self) -> bool:
        """Return True when the required environment variable is unset or empty."""
        return not self.api_key


class EvaluationMeta(BaseModel):
    """High-level metadata describing what is being evaluated.

    Attributes:
        name: Short human-readable name for the evaluation run.
        description: Longer explanation of the evaluation's purpose.
        task_type: Category of NLP task being evaluated.
    """

    name: str
    description: str = ""
    task_type: TaskType = "qa"

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("evaluation.name must not be empty.")
        return v


class TestGenerationConfig(BaseModel):
    """Settings that control how test cases are produced.

    Attributes:
        strategy: Whether cases are LLM-generated, hand-written, or both.
        num_cases: Target number of test cases to generate.
        difficulty_distribution: Fraction of cases per difficulty tier
            (must sum to 1.0).
        generator_model: Model used to synthesise test cases when
            strategy is 'llm_generated' or 'mixed'.
        seed: Optional random seed for reproducible generation.
    """

    strategy: GenerationStrategy = "manual"
    num_cases: int = 50
    difficulty_distribution: Dict[str, float] = Field(
        default_factory=lambda: {"easy": 0.33, "medium": 0.34, "hard": 0.33}
    )
    generator_model: Optional[str] = None
    seed: Optional[int] = None

    @field_validator("num_cases")
    @classmethod
    def _positive_cases(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"num_cases must be >= 1, got {v}.")
        return v

    @model_validator(mode="after")
    def _validate_distribution(self) -> "TestGenerationConfig":
        total = sum(self.difficulty_distribution.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(
                f"difficulty_distribution values must sum to 1.0, got {total:.4f}."
            )
        valid_keys = {"easy", "medium", "hard"}
        unknown = set(self.difficulty_distribution) - valid_keys
        if unknown:
            raise ValueError(
                f"Unknown difficulty keys in distribution: {unknown}. "
                f"Must be a subset of {valid_keys}."
            )
        return self

    @model_validator(mode="after")
    def _generator_model_required(self) -> "TestGenerationConfig":
        if self.strategy in ("llm_generated", "mixed") and not self.generator_model:
            raise ValueError(
                "test_generation.generator_model is required when "
                f"strategy is '{self.strategy}'."
            )
        return self


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------

_DEFAULT_METRICS: List[Metric] = [
    "semantic_similarity",
    "rouge1",
    "rouge2",
    "rougeL",
    "hallucination_detected",
    "toxicity_score",
    "relevance_score",
    "completeness_score",
]


class FrameworkConfig(BaseModel):
    """Root configuration object returned by :func:`load_config`.

    Attributes:
        evaluation: Name, description, and task type for this run.
        models: One or more model configurations to evaluate.
        metrics: Which metrics to compute for each model output.
        test_generation: How test cases are sourced or generated.
        embedding_model: Backend used for semantic similarity.
        output_folder: Directory where result files are written.
        debug: Enable verbose debug logging.
    """

    evaluation: EvaluationMeta
    models: List[ModelConfig]
    metrics: List[Metric] = Field(default_factory=lambda: list(_DEFAULT_METRICS))

    @field_validator("metrics", mode="before")
    @classmethod
    def _normalise_metrics(cls, v: object) -> List[str]:
        """Accept both a flat list and a grouped dict of metrics.

        Flat list (preferred)::

            metrics:
              - semantic_similarity
              - rouge1

        Grouped dict (also accepted)::

            metrics:
              accuracy:
                - type: semantic_similarity
              quality:
                - type: relevance_score
        """
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            flat: List[str] = []
            for group_items in v.values():
                if not isinstance(group_items, list):
                    raise ValueError(
                        "Each metrics group must be a list of items, "
                        f"got {type(group_items).__name__}."
                    )
                for item in group_items:
                    if isinstance(item, str):
                        flat.append(item)
                    elif isinstance(item, dict):
                        name = item.get("type") or item.get("name")
                        if not name:
                            raise ValueError(
                                f"Metric entry {item!r} must have a 'type' or 'name' key."
                            )
                        flat.append(name)
                    else:
                        raise ValueError(
                            f"Unexpected metric entry type: {type(item).__name__}."
                        )
            return flat
        raise ValueError(
            f"'metrics' must be a list or a grouped dict, got {type(v).__name__}."
        )
    test_generation: TestGenerationConfig = Field(default_factory=TestGenerationConfig)
    embedding_model: EmbeddingModel = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers")  # type: ignore[return-value]
    )
    output_folder: str = Field(
        default_factory=lambda: os.getenv("OUTPUT_FOLDER", "./data/results/")
    )
    debug: bool = Field(
        default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true"
    )

    @field_validator("models")
    @classmethod
    def _at_least_one_model(cls, v: List[ModelConfig]) -> List[ModelConfig]:
        if not v:
            raise ValueError("At least one model must be specified under 'models'.")
        ids = [m.id for m in v]
        if len(ids) != len(set(ids)):
            duplicates = {i for i in ids if ids.count(i) > 1}
            raise ValueError(f"Duplicate model ids found: {duplicates}.")
        return v

    @field_validator("metrics")
    @classmethod
    def _non_empty_metrics(cls, v: List[Metric]) -> List[Metric]:
        if not v:
            raise ValueError("At least one metric must be specified under 'metrics'.")
        return v

    def warn_missing_keys(self) -> List[str]:
        """Return a list of human-readable warnings for unset API keys."""
        warnings: List[str] = []
        for model in self.models:
            if model.missing_api_key():
                env_var = _PROVIDER_KEY_MAP.get(model.provider, "UNKNOWN")
                warnings.append(
                    f"Model '{model.id}' ({model.provider}): "
                    f"environment variable '{env_var}' is not set."
                )
        return warnings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path) -> FrameworkConfig:
    """Load and validate a :class:`FrameworkConfig` from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A fully validated :class:`FrameworkConfig` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required fields are missing or values are invalid.

    Example::

        config = load_config("config.yaml")
        print(config.evaluation.name)
        for model in config.models:
            print(model.id, model.provider)
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: '{path}'. "
            "Check the path and try again."
        )

    with path.open("r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}

    if not raw:
        raise ValueError(f"Configuration file '{path}' is empty.")

    try:
        return FrameworkConfig(**raw)
    except Exception as exc:
        raise ValueError(
            f"Invalid configuration in '{path}': {exc}"
        ) from exc
