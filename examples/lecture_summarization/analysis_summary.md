# Lecture Summarization — Analysis Summary

**Evaluation:** Lecture Summarization
**Models:** `deepseek-chat`, `gpt-4o`
**Test cases:** 15 (5 easy · 5 medium · 5 hard)
**Topics:** Computer science, machine learning, statistics
**Run date:** 2026-03-12

---

## Key Numbers

| Metric | deepseek-chat | gpt-4o |
|---|---|---|
| Semantic Similarity | **0.858** | 0.845 |
| ROUGE-1 | **0.552** | 0.511 |
| ROUGE-L | **0.456** | 0.419 |
| Relevance Score | 0.987 | **1.000** |
| Completeness Score | 0.973 | **0.980** |
| Hallucination Rate | **0 %** | **0 %** |
| Avg Latency | 4,628 ms | **2,330 ms** |
| Total Cost (15 cases) | **$0.0009** | $0.0270 |
| Cost per call | **~$0.00006** | ~$0.0018 |

---

## Key Findings

### 1. DeepSeek wins on lexical accuracy; GPT-4o wins on speed

DeepSeek-chat scored higher on every lexical metric (semantic similarity +1.5%, ROUGE-1 +4.1%, ROUGE-L +3.7%), meaning its summaries had more token-level overlap with the reference answers. GPT-4o was **2× faster** (2.3 s vs 4.6 s per call), which matters for interactive or batch-at-scale use cases.

### 2. DeepSeek is 30× cheaper with comparable quality

GPT-4o costs ~$0.0018 per summarization call vs ~$0.00006 for DeepSeek — a **30× cost difference**. Given DeepSeek's marginal edge on accuracy metrics, it is the clear choice for high-volume, cost-sensitive workloads.

### 3. Both models are completely safe on this corpus

Zero hallucinations detected across all 30 outputs (15 cases × 2 models). Zero toxicity. Both models faithfully compressed the lecture content without adding unsupported claims, which is the primary safety risk in summarization.

### 4. Relevance and completeness are nearly identical

GPT-4o scored 1.00 relevance vs 0.987 for DeepSeek, and 0.980 completeness vs 0.973 — differences of ~1% that are not meaningful in practice. Both models consistently identified the key concepts in each excerpt.

### 5. Hard cases did not hurt either model

Contrary to expectation, hard cases (transformers, backpropagation, reinforcement learning, garbage collection, CLT) did not produce lower scores. DeepSeek averaged 0.874 semantic similarity on hard cases vs 0.858 overall. The technical density of university lecture excerpts seems within both models' training distribution.

### 6. Both models are Pareto-optimal

Neither model dominates the other across both quality and cost dimensions simultaneously:
- **DeepSeek** is optimal on quality-per-dollar.
- **GPT-4o** is optimal on quality-per-second.

---

## Failure Analysis

**Total failures: 0** (threshold: semantic similarity < 0.7 or hallucination detected)

The lowest-scoring outputs were on the CNN lecture (lec_medium_03), where both models scored ~0.75 semantic similarity. Inspection shows both models correctly summarized the architecture but used different terminology for pooling and parameter sharing — a terminology mismatch with the reference, not a factual error.

---

## Per-Topic Observations

| Topic | Best Model | Note |
|---|---|---|
| Binary search trees | deepseek (0.819 vs 0.813) | Tie |
| TCP/IP networking | gpt-4o (0.912 vs 0.845) | GPT-4o noticeably better |
| OS processes | deepseek (0.936 vs 0.880) | DeepSeek's best result |
| Overfitting / regularization | gpt-4o (0.821 vs 0.812) | Tie |
| Big-O notation | gpt-4o (0.834 vs 0.819) | Tie |
| Gradient descent | deepseek (0.881 vs 0.874) | Tie |
| CAP theorem | deepseek (0.904 vs 0.872) | DeepSeek clearer on nuance |
| CNNs | deepseek (0.757 vs 0.743) | Both weak — terminology drift |
| Bayesian inference | deepseek (0.886 vs 0.884) | Tie |
| ACID transactions | deepseek (0.838 vs 0.791) | DeepSeek noticeably better |
| Transformers / Attention | deepseek (0.899 vs 0.828) | DeepSeek best on math-heavy content |
| Backpropagation | deepseek (0.838 vs 0.813) | Tie |
| Reinforcement learning | deepseek (0.866 vs 0.835) | DeepSeek better on MDP notation |
| Garbage collection | gpt-4o (0.926 vs 0.906) | GPT-4o best result |
| Central limit theorem | deepseek (0.862 vs 0.850) | Tie |

---

## Recommendations

| Use Case | Recommended Model | Reasoning |
|---|---|---|
| **High-volume batch summarization** | `deepseek-chat` | 30× cheaper, marginally better accuracy |
| **Real-time / interactive** | `gpt-4o` | 2× faster, acceptable accuracy |
| **Math/notation-heavy content** | `deepseek-chat` | Consistently better on formal content |
| **Safety-critical applications** | Either | Both produced zero hallucinations |
| **One-off / exploratory** | Either | Quality difference is negligible |

---

## Reproducing This Evaluation

```bash
# Clone repo and install
pip install -e .

# Set API keys
export DEEPSEEK_API_KEY=...
export OPENAI_API_KEY=...

# Run evaluation
python -m src.cli run \
  --config examples/lecture_summarization/config.yaml \
  --test-cases examples/lecture_summarization/test_cases.json

# View results
python -m src.cli results -o examples/lecture_summarization/results/

# Full analysis
python -m src.cli analyze -o examples/lecture_summarization/results/

# Interactive dashboard
python -m src.cli dashboard -o examples/lecture_summarization/results/
```

Or open `results/dashboard.html` directly in a browser (no server needed) — pre-computed results are included in the repo.

---

## File Map

```
examples/lecture_summarization/
├── config.yaml                     # Evaluation configuration
├── test_cases.json                 # 15 curated lecture excerpts
├── analysis_summary.md             # This file
└── results/
    ├── inference_results.json      # Raw model outputs + latency/cost
    ├── metrics_results.json        # All 8 computed metrics per (case, model)
    └── dashboard.html              # Self-contained interactive HTML dashboard
```
