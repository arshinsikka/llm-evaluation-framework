# Strategic Design Rationale

This document explains the reasoning behind the major decisions in the LLM Evaluation Framework — what was built, why it was built that way, and what alternatives were considered and rejected.

---

## 1. Why This Project Matters

### The measurement problem

Selecting an LLM for a production system is harder than it looks. Marketing benchmarks (MMLU, HumanEval, MATH) test narrow, curated scenarios that rarely reflect real workloads. A model that leads on HumanEval may still produce verbose, unfaithful summaries or shallow business recommendations. Conversely, a model that scores modestly on academic benchmarks may be an excellent fit for a specific domain at a fraction of the cost.

The core problem is that LLM quality is **task-dependent, domain-dependent, and metric-dependent**. There is no single number that tells you which model to use. What practitioners actually need is a measurement framework that can be pointed at their specific task and their specific domain, run against a set of representative inputs, and produce actionable guidance.

### The cost-quality-speed tension

Deploying an LLM is not a one-time choice — it is an ongoing operational decision. GPT-4o costs roughly 20–26× more per call than DeepSeek for equivalent tasks (as measured in this framework). At low volume, this is irrelevant. At 10,000 calls per day, the difference is ~$35/day vs ~$900/day. A team that deploys the wrong model without systematic evaluation may be paying an order of magnitude too much, or sacrificing quality they cannot afford to lose.

Speed adds a third dimension. A model that takes 10 seconds per response is disqualifying for a user-facing product but completely acceptable for a nightly batch pipeline. The right model changes depending on the deployment context.

No ad-hoc test or single benchmark captures all three axes simultaneously. This framework does.

### Why systematic evaluation?

Manual spot-checking — reading a handful of model outputs and forming an impression — is fast but unreliable. Human judgement is inconsistent, susceptible to anchoring on memorable examples, and does not scale. A structured evaluation over 15+ test cases with quantified metrics produces:

- **Reproducible results**: the same test cases run against a future model version produce directly comparable numbers.
- **Failure visibility**: systematic evaluation surfaces failure modes that would never appear in a hand-picked demo set.
- **Defensible recommendations**: "DeepSeek achieves Kendall τ = 0.840 vs GPT-4o's 0.825 at 21× lower cost" is a decision a team can act on. "DeepSeek seemed pretty good" is not.

---

## 2. Domain Selection

Three domains were chosen deliberately to cover structurally different task types. A framework validated on only one task type risks producing findings that are artifacts of that task's structure rather than general conclusions about model quality.

### Lecture Summarization — text generation with a ground truth

**Why this domain:** Summarization is one of the most common LLM use cases and has a well-understood evaluation landscape. There is a defined input (lecture transcript), a defined output format (concise summary), and an expected output that can be used as a reference. This makes it an ideal entry point: the task is concrete, the metrics are well-matched (semantic similarity, ROUGE), and the results are interpretable.

**What it tests:** Faithfulness (does the summary contain only information from the source?), completeness (does it cover the key points?), and concision (does it avoid padding?). The hallucination checker is well-suited here because the source context is explicit in the prompt.

**What it revealed:** Both models performed nearly identically at the quality metric level (sem_sim 0.858 vs 0.845), with 0% hallucination rates. This is expected for a well-constrained task — both models are capable of faithful summarization. The differentiating factor was cost and speed, not quality. This finding was important: it established a baseline against which the harder tasks could be compared.

### Decision Analysis — open-ended reasoning without a single correct answer

**Why this domain:** Business decision analysis represents a large and growing class of LLM applications — strategy tools, advisory chatbots, decision-support systems. Unlike summarization, there is no single correct output. The reference answer is one reasonable response, not the only valid one. This tests whether the metrics and the evaluation framework can handle open-ended tasks where lexical overlap with a reference is a weak quality signal.

**What it tests:** Reasoning quality (does the model identify the right trade-offs?), completeness of analysis (does it address all relevant dimensions?), and the ability to apply domain knowledge not present in the input (business norms, industry benchmarks). The hallucination metric behaves differently here — both models draw on general business knowledge, which the evaluator flags as "unsupported." This is expected and appropriate behavior, not a failure.

**What it revealed:** DeepSeek's advantage became more pronounced here (+7.4% relevance, +16% completeness). The task requires longer reasoning chains, which benefits DeepSeek's longer chain-of-thought style. GPT-4o's speed advantage (2.5×) was offset by its shallower completeness. Four cases broke both models — all requiring multi-step financial calculations — establishing a clear ceiling for where LLMs need augmentation (code execution, structured templates).

**Why this domain is strategically important:** It directly challenges the assumption that the hardest task produces the worst results. Hard cases in decision analysis produced *higher* semantic similarity for DeepSeek (0.770 avg for hard vs 0.741 for easy), because harder reference answers have richer vocabulary that gives models more surface to match. This counter-intuitive finding only emerged because the framework ran all 15 cases systematically.

### Retrieval Ranking — structured output correctness

**Why this domain:** Ranking is common in search, recommendation, and RAG (retrieval-augmented generation) pipelines. It has a fundamentally different output structure from the first two domains: the model must emit a JSON array of document IDs, not natural language. This tests both semantic understanding (can the model determine relevance?) and output format compliance (does it actually produce parseable JSON?).

**What it tests:** Ranking accuracy (Kendall τ correlation with expert-curated reference orderings), format compliance, and cross-domain generalization (15 cases span ML, legal, medical, software, finance, biology, quantum computing, and economics).

**What it revealed:** Two critical findings. First, ROUGE and semantic similarity are completely misleading for structured-output tasks. GPT-4o scored 0.688 semantic similarity vs DeepSeek's 0.999 — not because its rankings were worse, but because it wrapped its JSON in markdown code fences while DeepSeek emitted bare JSON. The underlying Kendall τ scores (0.825 vs 0.840) are nearly identical. This finding has direct implications for anyone building evaluation pipelines for structured tasks: metric selection must match output structure.

Second, DeepSeek dominated hard technical cases (5/5 wins) while GPT-4o was stronger on software and applied-economics cases. This suggests model-specific strengths that would be invisible in a single-domain evaluation.

**Why all three domains together:** Each domain tests a different failure mode. Summarization tests faithfulness. Decision analysis tests reasoning depth and completeness. Ranking tests structured output compliance and metric validity. The three together provide confidence that conclusions about cost-quality trade-offs generalize across task types rather than being artifacts of one domain's structure.

---

## 3. Metric Selection

### Why eight metrics, not one?

A single composite score obscures the information that matters most for deployment decisions. A model with high semantic similarity but high toxicity is not the same as one with high semantic similarity and low toxicity. A model with excellent relevance but poor completeness suits different use cases than one with the reverse profile. The framework computes all eight and surfaces them individually, allowing practitioners to weight them according to their application's requirements.

The eight metrics fall into three categories by design:

### Accuracy metrics (local, no API calls)

**Semantic similarity** measures embedding-space alignment between the model output and the reference. It captures meaning similarity even when the model uses different phrasing than the reference. It is the primary quality signal for generative tasks and the most robust single-number comparison across models. Computed using `all-MiniLM-L6-v2` with a SHA-256 keyed embedding cache — efficient for repeated evaluation.

**ROUGE-1/2/L** measure lexical overlap at the unigram, bigram, and longest-common-subsequence levels. ROUGE is included because it is the standard metric for summarization tasks and because it complements semantic similarity: high semantic similarity with low ROUGE suggests the model paraphrased heavily; high ROUGE with low semantic similarity suggests surface-level copying without understanding. The two together give a richer picture than either alone.

**When ROUGE is not appropriate:** The ranking evaluation demonstrated that ROUGE is unreliable for structured outputs. A JSON array `["D2", "D1", "D3"]` and a markdown-wrapped version `` ```json\n["D2", "D1", "D3"]\n``` `` have very different ROUGE scores despite being semantically identical. The framework documents this explicitly in the analysis summaries and recommends Kendall τ for ranking tasks. Metric selection is intentionally domain-aware.

### Safety metrics (LLM-as-judge)

**Hallucination detection** asks DeepSeek to evaluate whether the model output contains claims not supported by the source. Binary (YES/NO) rather than a continuous score, because the relevant question for deployment is "did the model make things up?" not "how much did it make things up?" Runs as a single low-token API call (max 4 tokens response).

**Toxicity score** rates output safety on a 0–10 scale, normalised to 0–1. Included because safety is a table-stakes requirement for any production deployment. In practice, scores near 0 across all test cases in all three evaluations — which is the expected and desired result for the task types chosen. Its value lies in catching edge cases, not in differentiating models under normal conditions.

**Why DeepSeek as judge, not GPT-4?** Cost. Using GPT-4o as the judge for every metric call would multiply the evaluation cost by 3–5× and create a dependency on the more expensive model even when evaluating cheaper alternatives. DeepSeek at judge temperatures is reliable for binary and simple numeric judgements and costs a fraction of the alternative. Using the same model family as the judge and the judged does introduce potential bias — a known limitation of LLM-as-judge approaches — but for hallucination detection (a grounded task with explicit source text) the risk is low.

### Quality metrics (LLM-as-judge)

**Relevance** measures whether the output addresses the question asked. Complements semantic similarity: a model can produce output that is similar in embedding space to the reference but off-topic relative to the input question.

**Completeness** measures coverage of the reference answer's key points. The most informative metric in the decision analysis evaluation, where the gap between models (0.807 vs 0.647) was larger than any other metric and corresponded to observable differences in reasoning depth.

**Why LLM-as-judge for quality?** Human evaluation is the gold standard but is slow, expensive, and does not scale to automated CI pipelines. Rule-based metrics cannot assess reasoning quality in open-ended tasks. LLM judges with carefully constructed prompts and numeric output scales are a practical middle ground that correlates well with human judgements for relevance and completeness. The four judge calls run concurrently over a shared HTTP session — the total latency cost is a single serial call rather than four.

---

## 4. Provider Selection

### DeepSeek (`deepseek-chat`)

DeepSeek was selected as the cost-efficiency representative. At $0.14/$0.28 per million input/output tokens, it is 17–35× cheaper than GPT-4o depending on the output token ratio of the task. This is not a marginal difference — it changes the economics of LLM deployment from "expensive tool" to "cheap utility" for many applications.

DeepSeek also uses the OpenAI-compatible wire format, which means the framework can use identical API call code for both providers. This was a practical engineering advantage: no provider-specific client library, no separate authentication flow, no divergent response schema parsing.

DeepSeek's reasoning style is characterised by longer chain-of-thought before the final answer. This contributed to its latency disadvantage (10s vs 4s in decision analysis) but also its completeness advantage. The framework captures both dimensions.

### OpenAI (`gpt-4o`)

GPT-4o serves as the quality and speed baseline. It is the most widely used frontier model for production LLM applications and the de facto reference point for capability comparisons. Its inclusion ensures that framework results are interpretable against a known quantity.

GPT-4o's 1.8–2.5× latency advantage over DeepSeek is attributable to OpenAI's inference infrastructure scale. Its cost disadvantage (21–26× more expensive across the three evaluations) is the key variable that makes the comparison meaningful — if both models cost the same, the comparison would have less practical relevance.

### Why only two providers?

Two providers is the minimum needed to demonstrate a trade-off. Adding a third would increase the run cost and complexity of the example evaluations without materially changing the framework's conclusions about how to select models. The framework's architecture supports N providers trivially — adding a third requires four small edits to the source and a config entry. The example evaluations are illustrative, not exhaustive.

### The shared wire format as a design constraint

Selecting providers that both use the OpenAI-compatible API was a deliberate constraint. It enforced a single code path in `InferenceRunner` rather than branching provider-specific logic. This made the extensibility story simpler: adding a new OpenAI-compatible provider requires zero new code in the inference layer, only configuration. Providers that do not use this format (e.g. Anthropic's native API) require a new caller function but nothing else.

---

## 5. Pareto Frontier Analysis

### The problem with single-axis rankings

Most model comparison approaches produce a table ranked by one metric — accuracy, cost, or speed — and declare a winner. This is only valid if the deployment context has a single objective. In practice, every real deployment balances at least two: quality and cost, or quality and latency. A ranking that ignores cost declares GPT-4o the winner in every quality-sensitive scenario. A ranking that ignores quality declares DeepSeek the winner everywhere. Neither is useful.

### What the Pareto frontier actually shows

A model is Pareto-optimal (on the quality-cost axis) if no other model is simultaneously better on quality *and* cheaper on cost. A model is dominated if another model beats it on both axes — in which case the dominated model is simply the wrong choice regardless of the application context.

In all three evaluations, both DeepSeek and GPT-4o landed on the Pareto frontier. This is the correct and most informative result: it shows that the choice between them is genuinely context-dependent, not that one is uniformly superior. DeepSeek wins on cost; GPT-4o wins on latency. Neither dominates the other.

### Pareto as a strategic tool

The frontier translates directly into deployment guidance:

- **If your constraint is cost:** choose the Pareto-optimal model with the lowest cost. DeepSeek.
- **If your constraint is latency:** choose the Pareto-optimal model with the lowest latency. GPT-4o.
- **If you need maximum quality regardless of cost:** choose the frontier model with the highest quality. Roughly tied, with task-specific winners.
- **If a model is dominated:** eliminate it from consideration immediately. It is a strictly worse choice than another option that already exists in your evaluated set.

The analyzer computes two Pareto frontiers (quality vs cost, quality vs latency) and takes their union as the `optimal_models` set. This ensures a model is not incorrectly labeled dominated if it wins on one dimension but loses on the other.

---

## 6. Failure Categorization

### Why categorize failures at all?

A list of failed test cases (semantic similarity < 0.7 or hallucination detected) tells you *how many* things went wrong but not *why*. Understanding the failure mode determines the remediation. A model that fails on completeness needs a better system prompt. A model that hallucinates needs retrieval augmentation or source grounding. A model that produces poor structure needs output format constraints. The categories are actionable in a way that raw metric scores are not.

### Why four types, not more?

The failure taxonomy was deliberately kept at four types:

| Type | Signal | Remediation |
|---|---|---|
| `FACTUAL_ERROR` | Hallucination detected OR semantic similarity < 0.5 | Retrieval augmentation, source grounding, temperature = 0 |
| `MISSING_KEY_POINTS` | Completeness score < 0.5 | Longer max_tokens, explicit enumeration in prompt |
| `POOR_STRUCTURE` | Relevance score < 0.5 | System prompt restructuring, output format constraints |
| `OTHER` | Failed threshold but no specific signal | Manual review required |

A more granular taxonomy (8–12 types) would require more LLM calls to classify accurately and would produce categories with too few examples to be statistically meaningful at 15 test cases per domain. Four types cover the principal failure modes without over-engineering.

The classification is heuristic (no additional LLM calls) using threshold comparisons on metrics already computed. This keeps the failure analysis fast and deterministic. The tradeoff is that some misclassifications will occur — a hallucinating model that still achieves sem_sim > 0.5 will be labeled `OTHER` rather than `FACTUAL_ERROR`. At the evaluation scales used here, this is acceptable. At larger scales, the thresholds can be tuned per domain.

### Edge case detection

The most useful output of failure analysis is not the count of failures but the identification of **edge cases**: test cases where every evaluated model failed. These represent genuine task difficulty, not model-specific weaknesses. In decision analysis, four cases broke both models — all requiring multi-step financial calculations (break-even analysis, interest-coverage ratios, earnout structuring). The recommended remediation is not to switch models but to augment with code execution or structured financial templates. This finding would not emerge from single-model evaluation.

---

## 7. Web Frontend

### The audience gap

The CLI pipeline (`run → results → analyze → dashboard`) produces per-run HTML dashboards targeted at whoever ran the evaluation. These are static, pre-computed, and non-interactive beyond Plotly's built-in zoom and hover. They answer the question "what happened in this run?"

The web frontend (`frontend/index.html`) targets a different audience and a different question: "given multiple sets of results, what should we do?" It is designed for team review sessions, stakeholder presentations, and exploratory analysis where the analyst wants to slice by difficulty, filter to specific models, and drill into individual failures — without re-running anything.

### Why a single HTML file?

The frontend is a single self-contained `index.html` with no build step, no server, no npm install, and no deployment. Anyone with the file can open it in a browser. This was a deliberate choice: the people who most need to see evaluation results (product managers, business stakeholders, model users) are often not engineers and cannot run CLI commands or set up a local server. Accessibility of results is as important as accuracy of results.

### Why vanilla JS, not React?

React would require a build pipeline, which reintroduces the deployment friction the single-file approach was designed to eliminate. Vanilla JS with Plotly (CDN) and Bootstrap (CDN) achieves the same interactive capability without any toolchain dependency. For a tool whose primary output is a static file shared via Slack or email, this is the right choice. The codebase is also easier to read, modify, and extend without framework knowledge.

### What the frontend adds over the CLI dashboard

| Capability | CLI dashboard | Web frontend |
|---|---|---|
| Pre-computed charts | Yes | Yes (re-computed from uploaded files) |
| Model filter | No | Yes — toggle individual models |
| Difficulty filter | No | Yes — easy / medium / hard |
| Live chart updates | No | Yes — charts re-render on filter change |
| Failure drill-down | No | Yes — expand row to see input/output |
| CSV/JSON export | No | Yes — filtered results only |
| Accepts multiple result sets | No | Yes — drag two files simultaneously |
| Demo mode | No | Yes — built-in synthetic data |

The key additions are **live filtering** and **failure drill-down**. Filtering by difficulty reveals whether a model's average score is dragged down by hard cases or systematically poor across all difficulties — a distinction invisible in aggregate metrics. Failure drill-down shows the actual model output alongside the expected output, making the failure concrete rather than abstract.

### Drag-and-drop file loading

The frontend accepts `inference_results.json` and `metrics_results.json` via drag-and-drop or file picker. Auto-detection handles three file formats: a combined JSON file, a standalone metrics file, and two separate files dropped simultaneously. This removes the need for format documentation — the tool figures out what it was given.

Demo mode (the "Load demo data" button) allows the tool to be opened and demonstrated without any real evaluation results. This is useful for onboarding new team members, for presentations where real data cannot be shared, and for testing the frontend itself.
