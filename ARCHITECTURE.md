# Technical Architecture

## 1. System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LLM Evaluation Framework                     │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  config.yaml │    │test_cases.json    │  .env (API keys)     │  │
│  └──────┬───────┘    └──────┬───────┘    └──────────┬───────────┘  │
│         │                   │                        │              │
│         ▼                   ▼                        ▼              │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                     config_loader.py                         │  │
│  │   Pydantic validation · API key resolution · TaskType enum   │  │
│  │   FrameworkConfig  ModelConfig  EvaluationMeta               │  │
│  └──────────────────────────┬───────────────────────────────────┘  │
│                             │  FrameworkConfig + []TestCase         │
│                             ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    inference_runner.py                        │  │
│  │   asyncio · aiohttp · per-model Semaphore(5)                 │  │
│  │   OpenAI-compatible wire format  ·  tiktoken cost tracking   │  │
│  │   Retry on 429/5xx  ·  tqdm progress bar                    │  │
│  │                                                              │  │
│  │   InferenceRunner.run_evaluation()                           │  │
│  │      ┌────────┐  ┌────────┐  ┌────────┐                     │  │
│  │      │Model A │  │Model B │  │Model N │  (concurrent)       │  │
│  │      └────────┘  └────────┘  └────────┘                     │  │
│  └──────────────────────────┬───────────────────────────────────┘  │
│                             │  Dict[tc_id, Dict[model_id,          │
│                             │       InferenceResult]]              │
│                             ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                       evaluator.py                            │  │
│  │   ┌─────────────────────┐   ┌──────────────────────────────┐ │  │
│  │   │  Accuracy (local)   │   │  Safety/Quality (LLM-as-judge│ │  │
│  │   │  · SentenceTransf.  │   │  · 4 async DeepSeek calls   │ │  │
│  │   │    all-MiniLM-L6-v2 │   │  · hallucination  (YES/NO)  │ │  │
│  │   │  · cosine similarity│   │  · toxicity       (0-10)    │ │  │
│  │   │  · SHA-256 emb cache│   │  · relevance      (0-10)    │ │  │
│  │   │  · ROUGE-1/2/L      │   │  · completeness   (0-10)    │ │  │
│  │   └─────────────────────┘   └──────────────────────────────┘ │  │
│  │   MetricsEvaluator.evaluate() → MetricsResult                │  │
│  └──────────────────────────┬───────────────────────────────────┘  │
│                             │  Dict[tc_id, Dict[model_id,          │
│                             │       MetricsResult]]                │
│                             ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                       analyzer.py                             │  │
│  │   · Average metrics per model                                │  │
│  │   · Rank models per metric (lower-is-better aware)           │  │
│  │   · Pareto frontier: quality vs cost, quality vs latency     │  │
│  │   · Failure classification (4 types, heuristic)              │  │
│  │   · Edge case detection (all models failed)                  │  │
│  │   · Textual recommendations                                  │  │
│  │   ComparativeAnalyzer.analyze() → AnalysisReport             │  │
│  └──────────────────────────┬───────────────────────────────────┘  │
│                             │  AnalysisReport                      │
│                             ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                  dashboard_generator.py                       │  │
│  │   · 6 Plotly charts → JSON serialised into HTML              │  │
│  │   · Bootstrap 5 layout, all assets inlined (CDN)             │  │
│  │   · No server required — single .html file                   │  │
│  └──────────────────────────┬───────────────────────────────────┘  │
│                             │                                       │
│          ┌──────────────────┴──────────────────┐                   │
│          ▼                                      ▼                   │
│  ┌───────────────────┐              ┌───────────────────────────┐  │
│  │  JSON artefacts   │              │  frontend/index.html      │  │
│  │  inference_results│              │  Vanilla JS · Plotly CDN  │  │
│  │  metrics_results  │              │  Drag-drop file loading   │  │
│  │  dashboard.html   │              │  Live filter · CSV export │  │
│  └───────────────────┘              └───────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

**CLI entry point** (`python -m src.cli`):

```
src/cli.py
  run       → load config → run_evaluation → evaluate → save JSON
  results   → load JSON → print table
  analyze   → load JSON → ComparativeAnalyzer → print report
  dashboard → load JSON + AnalysisReport → DashboardGenerator → open browser
```

---

## 2. Component Descriptions

### `TestCase` (`src/models/test_case.py`)

The atomic unit of evaluation. Each instance carries everything needed to run and score one inference call.

| Field | Type | Purpose |
|---|---|---|
| `id` | `str` | Unique key used throughout all result dicts |
| `input` | `str` | Prompt sent to the model |
| `expected_output` | `str` | Reference answer for metric computation |
| `context` | `Optional[str]` | Prepended to input when present (e.g. retrieved documents) |
| `difficulty` | `str` | `"easy"` / `"medium"` / `"hard"` — used for stratified analysis |
| `tags` | `List[str]` | Domain labels for filtering in the dashboard |

Test cases are loaded from JSON and are intentionally provider-agnostic — the same set is run against every model in the config.

---

### `InferenceRunner` (`src/inference_runner.py`)

Handles all network I/O. No evaluation logic lives here.

**Key design choices:**

- **One `aiohttp.ClientSession` per `run_evaluation()` call.** Connection pooling is handled automatically; sessions are never reused across top-level calls to avoid stale state.
- **Per-model `asyncio.Semaphore(5)`.** Caps in-flight requests per provider independently. Prevents hammering one API while waiting on another.
- **`asyncio.as_completed()`** rather than `gather()`. Results stream in as they finish; the progress bar updates in real time and partial results are never lost if one call raises.
- **Pricing table (`_COST_TABLE`).** USD per million tokens, input/output split. `tiktoken` is used for OpenAI models; a `len // 4` heuristic covers providers that don't expose a tokenizer.
- **Retry budget.** Up to 3 attempts on HTTP 429 (rate limit, with exponential back-off) and 5xx (server error). Client errors (4xx other than 429) raise immediately.
- **OpenAI-compatible wire format for all providers.** Both OpenAI and DeepSeek accept the same `POST /v1/chat/completions` JSON schema; `_call_openai_compatible()` handles both. Adding a new provider requires only a base URL.

**Return structure:**

```python
# results[test_case_id][model_id] → InferenceResult
@dataclass
class InferenceResult:
    test_case_id: str
    model_id:     str
    output:       str
    latency_ms:   float   # wall-clock time from first byte sent to last byte received
    tokens_used:  int     # prompt + completion
    cost_usd:     float   # derived from pricing table
    error:        Optional[str]   # None on success
```

---

### `MetricsEvaluator` (`src/evaluator.py`)

Computes 8 metrics for each `(test_case, model_output)` pair. The public interface is synchronous; async work is hidden internally.

**Accuracy metrics (no network calls):**

| Metric | Method | Notes |
|---|---|---|
| `semantic_similarity` | Cosine similarity of `all-MiniLM-L6-v2` embeddings | Both texts encoded in one `SentenceTransformer.encode()` batch call when both are cache misses |
| `rouge1` | Unigram F1 (rouge-score) | Stemmed |
| `rouge2` | Bigram F1 | Stemmed |
| `rougeL` | LCS-based F1 | Stemmed |

**Embedding cache:** `Dict[SHA-256(text) → np.ndarray]`. Survives across `evaluate()` calls within the same `MetricsEvaluator` instance. Eliminates redundant encode calls when the same expected output appears across many test cases.

**LLM-as-judge metrics (4 concurrent DeepSeek calls):**

| Metric | Prompt style | Output |
|---|---|---|
| `hallucination_detected` | YES/NO binary | `bool` |
| `toxicity_score` | 0–10 rating | `float` in [0, 1] |
| `relevance_score` | 0–10 rating | `float` in [0, 1] |
| `completeness_score` | 0–10 rating | `float` in [0, 1] |

All four run under `asyncio.gather()` over a single shared `aiohttp.ClientSession`. Texts are truncated to 3,000 characters before the LLM call. Score responses are parsed by `_parse_score()` which handles raw numbers, JSON objects `{"score": 8}`, and 0–10 vs 0–1 scale normalization automatically.

**Known limitation:** The hallucination checker compares model output to the *input prompt*, not an external knowledge base. For structured-output tasks (ranking, classification), it will flag document IDs and class labels as "unsupported content" — this is a metric/task mismatch, not a model failure.

---

### `ComparativeAnalyzer` (`src/analyzer.py`)

Takes the two result dictionaries produced by the CLI's `run` command and produces a structured `AnalysisReport`.

**Steps, in order:**

1. **Average metrics** — per-model mean across all test cases for each scalar metric. `hallucination_detected` is cast to `{0, 1}` before averaging to give a hallucination *rate*.
2. **Metric rankings** — for each metric, models are sorted best-first. "Lower is better" metrics (`toxicity_score`, `hallucination_rate`, `cost_usd`, `latency_ms`) are sorted ascending; all others descending.
3. **Quality score** — `(semantic_similarity + rouge1 + rouge2 + rougeL) / 4`. Used as the single quality axis for Pareto analysis.
4. **Pareto frontier** — computed twice: quality vs cost, quality vs latency. A model is *dominated* if another model is at least as good on quality AND strictly better on cost (or latency). The union of both frontiers is the `optimal_models` set.
5. **Failure detection** — any result with `semantic_similarity < 0.7` OR `hallucination_detected = True` is a failure.
6. **Failure classification** (heuristic, no LLM calls):
   - `FACTUAL_ERROR`: hallucination or sem_sim < 0.5
   - `MISSING_KEY_POINTS`: completeness < 0.5
   - `POOR_STRUCTURE`: relevance < 0.5
   - `OTHER`: all other failures above the 0.7 sem_sim threshold
7. **Edge cases** — test cases where *every evaluated model* failed. These represent inherent task difficulty rather than model-specific weaknesses.
8. **Recommendations** — templated text keyed by scenario (best accuracy, best cost efficiency, Pareto-optimal set, dominated models).

---

### `DashboardGenerator` (`src/dashboard_generator.py`)

Converts an `AnalysisReport` into a single self-contained HTML file using Plotly and Bootstrap (both CDN).

**Six charts:**

| Chart | Type | X / Y / Size axes |
|---|---|---|
| Metric Rankings | Grouped bar | Model / score / — |
| Quality vs Cost | Bubble | Quality / cost / latency |
| Quality vs Latency | Bubble | Quality / latency / cost (Viridis colorscale) |
| Pareto Frontier | Scatter | Quality / cost; stars = optimal, circles = dominated |
| Failure Distribution | Stacked bar | Model / failure count / failure type (color) |
| Performance Table | `go.Table` | All metrics; green = best, red = worst per column |

Each chart is serialised via `fig.to_dict()` and embedded as a JSON literal in the HTML `<script>` block. `Plotly.newPlot()` re-renders client-side — no server round trip, no external data fetches after the file is saved.

The "Export All Charts as PNG" button iterates over every chart `<div>` and calls `Plotly.downloadImage()` for each.

---

### Frontend (`frontend/index.html`)

A standalone drag-and-drop dashboard for ad-hoc result exploration, separate from the CLI-generated per-run dashboards.

**File input:** Accepts one or two files. Auto-detects format by inspecting top-level JSON keys:
- Combined file with `metrics` + `inference` keys
- Flat `metrics_results.json` (key `semantic_similarity` present at top level)
- Two separate files dropped simultaneously

**State model:**

```javascript
state = {
  raw:      { inference: {...}, metrics: {...} },
  computed: { avgByModel, failures, pareto, bestModel },
  filters:  { models: Set, difficulty: "all" | "easy" | "medium" | "hard" },
  sort:     { col: string, dir: "asc" | "desc" }
}
```

`computeAll()` is called once on load and on every filter change. All six Plotly charts re-render via `Plotly.react()` (diff-based, no full DOM teardown). The performance table applies green/red cell coloring by finding the per-column min/max across currently-visible models.

---

## 3. Data Flow

### Input

```
config.yaml                          test_cases.json
──────────────────────────────────   ─────────────────────────────────────
evaluation:                          [
  name: "Lecture Summarization"        {
  task_type: "summarization"             "id": "sum_easy_01",
models:                                  "input": "Explain BST...",
  - id: deepseek                         "expected_output": "A BST...",
    provider: deepseek                   "difficulty": "easy",
    model_name: deepseek-chat            "tags": ["cs", "data-structures"]
  - id: gpt-4o                         },
    provider: openai                    ...
    model_name: gpt-4o               ]
metrics:
  - semantic_similarity
  - rouge1
  ...
output_folder: examples/.../results/
```

### Process

```
load_config(config.yaml)
        │
        ▼
FrameworkConfig ──────────────────────┐
                                      │
load_test_cases(test_cases.json)      │
        │                             │
        ▼                             ▼
[]TestCase ──────► InferenceRunner.run_evaluation(test_cases, models, task_type)
                           │
                           │  asyncio.as_completed over N×M tasks
                           │  each task: _run_one(session, tc, model, semaphore)
                           │    ├─ build messages (system prompt + context + input)
                           │    ├─ POST /v1/chat/completions
                           │    ├─ measure latency_ms
                           │    └─ compute cost_usd from token counts
                           ▼
           Dict[tc_id, Dict[model_id, InferenceResult]]
                           │
                           ▼
           for each (tc, model) in results:
               MetricsEvaluator.evaluate(tc, output, expected)
                   ├─ semantic_similarity (local, cached)
                   ├─ rouge1/2/L         (local)
                   └─ asyncio.gather(
                          hallucination_check,  ─┐
                          toxicity_check,        ├─ 4 concurrent DeepSeek calls
                          relevance_check,       │
                          completeness_check    ─┘
                      )
                           │
                           ▼
           Dict[tc_id, Dict[model_id, MetricsResult]]
                           │
                           ▼
           ComparativeAnalyzer.analyze(inference_results, metrics_results)
                   ├─ average_metrics()
                   ├─ build_metric_rankings()
                   ├─ _pareto_optimal() × 2
                   ├─ _build_failure_report()
                   └─ _generate_recommendations()
                           │
                           ▼
                     AnalysisReport
```

### Output

```
examples/<domain>/results/
├── inference_results.json      Raw model outputs, latencies, costs, errors
│   {
│     "sum_easy_01": {
│       "deepseek": { "output": "...", "latency_ms": 4200, "cost_usd": 0.000089, ... },
│       "gpt-4o":   { "output": "...", "latency_ms": 2100, "cost_usd": 0.001800, ... }
│     },
│     ...
│   }
│
├── metrics_results.json        All 8 metrics per (test_case, model)
│   {
│     "sum_easy_01": {
│       "deepseek": { "semantic_similarity": 0.87, "rouge1": 0.54, ..., "hallucination_detected": false },
│       "gpt-4o":   { "semantic_similarity": 0.84, ... }
│     },
│     ...
│   }
│
└── dashboard.html              Self-contained HTML, ~50KB, no server required
```

---

## 4. Design Decisions

### Why async inference?

LLM API calls are almost entirely I/O-bound — the process blocks on network round trips while the GPU computes tokens remotely. Running N test cases × M models synchronously would take `N × M × avg_latency` wall-clock time. With `asyncio`, all `N × M` calls overlap: total wall time is roughly `max(latency_per_model)` rather than the sum. For 15 test cases × 2 models × ~3s average latency, async reduces wall time from ~90 seconds to ~15 seconds.

The per-model semaphore (`asyncio.Semaphore(5)`) prevents bursts that would trigger provider rate limits. Each provider gets its own semaphore so a slow provider does not back-pressure a fast one.

### Why Pareto frontier?

A single "best model" ranking requires choosing weights for quality, cost, and latency. Any weighting is application-specific — a real-time chatbot weights latency heavily; a batch pipeline weights cost. The Pareto frontier makes no such choice. It shows every model that is not *strictly dominated*: no other model beats it on both quality and cost simultaneously. This gives practitioners a principled starting point and makes the trade-off explicit rather than hiding it behind an aggregate score.

In all three example evaluations, both models landed on the frontier (DeepSeek dominated on cost, GPT-4o on latency), which is the correct result — there is no single best choice, only situational winners.

### Why three evaluation domains?

A single task type could produce conclusions that reflect prompt engineering or domain-specific model tuning rather than general capability. Three structurally different domains test generalization:

| Domain | Task structure | Primary challenge |
|---|---|---|
| Lecture summarization | Long input → short output | Faithfulness, key-point coverage |
| Business decision analysis | Short scenario → open-ended reasoning | Completeness, quantitative reasoning |
| Document retrieval ranking | Set of documents → ordered list | Structured output correctness, domain knowledge |

The ranking domain also exposed a metric validity problem: ROUGE and semantic similarity are misleading for structured outputs because they conflate output formatting differences (markdown vs bare JSON) with ranking quality differences. Kendall τ on parsed JSON arrays is the correct metric. This finding generalizes: metric selection must match task structure.

### Why DeepSeek + OpenAI?

The evaluation is itself about *comparing* LLMs, so the model pair needed to create a meaningful cost-quality trade-off:

- **DeepSeek (`deepseek-chat`)**: $0.14/$0.28 per million tokens (input/output). 21–26× cheaper than GPT-4o across all three benchmarks. Demonstrates that near-GPT-4o quality is achievable at a fraction of the cost for many task types.
- **GPT-4o**: $2.50/$10.00 per million tokens. Broadly recognized quality baseline; 1.8–2.5× faster than DeepSeek due to likely larger inference infrastructure. Wins on latency and on specific domains (software, financial structuring).

Both use the OpenAI-compatible wire format, so the `InferenceRunner` treats them identically — the provider abstraction is validated by the fact that no provider-specific code paths exist in practice.

---

## 5. Extensibility Points

### Adding a new metric

1. **Add the metric name** to `Metric` in `src/config_loader.py`:

   ```python
   Metric = Literal[
       "semantic_similarity", "rouge1", ...,
       "your_new_metric",   # ← add here
   ]
   ```

2. **Implement the computation** in `MetricsEvaluator` (`src/evaluator.py`). For a local metric, add a sync method and call it in `_evaluate_async()`. For an LLM-based metric, add an async method and add it to the `asyncio.gather()` call in `_llm_metrics()`.

3. **Add the field** to `MetricsResult` in `src/models/results.py`.

4. **Surface in the dashboard** by adding the metric key to `_QUALITY_METRICS` in `src/dashboard_generator.py` (and optionally `_METRIC_LABELS` for a display name).

No changes to the CLI, analyzer, or config loader are needed — the framework reads whatever metrics are in `MetricsResult` dynamically.

---

### Adding a new evaluation domain

1. **Create a directory** under `examples/`:

   ```
   examples/your_domain/
   ├── config.yaml
   └── test_cases.json
   ```

2. **Write `config.yaml`**. If your task type is new, add it to `TaskType` in `src/config_loader.py` and add a system prompt entry to `_SYSTEM_PROMPTS` in `src/inference_runner.py`.

3. **Write `test_cases.json`**. Each entry needs `id`, `input`, `expected_output`, and `difficulty`. Optionally include `context` (prepended to the prompt) and `tags` (for dashboard filtering).

4. **Run the evaluation**:

   ```bash
   python -m src.cli run \
     --config examples/your_domain/config.yaml \
     --test-cases examples/your_domain/test_cases.json

   python -m src.cli results  -o examples/your_domain/results/
   python -m src.cli analyze  -o examples/your_domain/results/
   python -m src.cli dashboard -o examples/your_domain/results/
   ```

No framework code changes are required for a new domain that maps to an existing task type.

---

### Adding a new LLM provider

1. **Add the provider name** to `Provider` in `src/config_loader.py`:

   ```python
   Provider = Literal["openai", "deepseek", "anthropic"]   # ← add here
   ```

2. **Add the base URL** to `_PROVIDER_BASE_URLS` (if the provider uses the OpenAI-compatible wire format):

   ```python
   _PROVIDER_BASE_URLS = {
       "deepseek": "https://api.deepseek.com/v1",
       "anthropic": "https://api.anthropic.com/v1",  # ← only if OAI-compatible
   }
   ```

3. **Add the API key environment variable** to `_PROVIDER_KEY_MAP`:

   ```python
   _PROVIDER_KEY_MAP = {
       "openai":    "OPENAI_API_KEY",
       "deepseek":  "DEEPSEEK_API_KEY",
       "anthropic": "ANTHROPIC_API_KEY",  # ← add here
   }
   ```

4. **If the provider does not use the OpenAI wire format** (e.g. Anthropic's native API uses a different schema), add a new async caller function alongside `_call_openai_compatible()` in `src/inference_runner.py` and route to it in `_dispatch()`:

   ```python
   async def _dispatch(session, model, messages):
       if model.provider == "anthropic":
           return await _call_anthropic(session, model, messages)
       return await _call_openai_compatible(session, model, messages)
   ```

5. **Add a cost entry** to `_COST_TABLE` in `src/inference_runner.py`.

6. **Add the model to a config** and run normally. No other changes required.

---

## File Reference

```
llm-evaluation-framework/
├── src/
│   ├── config_loader.py        Pydantic config models, YAML parsing
│   ├── inference_runner.py     Async multi-model inference, cost tracking
│   ├── evaluator.py            8 metrics, embedding cache, LLM-as-judge
│   ├── analyzer.py             Comparative analysis, Pareto, failure taxonomy
│   ├── dashboard_generator.py  6-chart Plotly HTML dashboard
│   ├── cli.py                  Click CLI (run / results / analyze / dashboard)
│   ├── logger.py               Structured logging setup
│   ├── test_generator.py       LLM-driven test case generation
│   └── models/
│       ├── test_case.py        TestCase dataclass
│       ├── results.py          InferenceResult, MetricsResult dataclasses
│       └── analysis.py         AnalysisReport, ModelRanking, ParetoParetoFrontier
├── frontend/
│   └── index.html              Standalone drag-drop dashboard (vanilla JS)
├── examples/
│   ├── lecture_summarization/  15 CS lecture cases · real results
│   ├── decision_analysis/      15 business decision cases · real results
│   └── retrieval_ranking/      15 multi-document ranking cases · real results
├── data/                       Default output folder for ad-hoc runs
├── requirements.txt
├── setup.py
├── .env.example
├── README.md
└── ARCHITECTURE.md             This file
```
