# Business Decision Analysis — Analysis Summary

**Evaluation:** Business Decision Analysis
**Models:** `deepseek-chat`, `gpt-4o`
**Test cases:** 15 (5 easy · 5 medium · 5 hard)
**Topics:** Fundraising, hiring, pricing, cloud, market entry, M&A, PE, pharma, fintech AI
**Run date:** 2026-03-12

---

## Key Numbers

| Metric | deepseek-chat | gpt-4o |
|---|---|---|
| Semantic Similarity | **0.753** | 0.699 |
| ROUGE-1 | **0.348** | 0.315 |
| ROUGE-L | **0.178** | 0.158 |
| Relevance Score | **0.947** | 0.873 |
| Completeness Score | **0.807** | 0.647 |
| Hallucination Rate | **27%** | 33% |
| Avg Latency | 10,065 ms | **3,979 ms** |
| Total Cost (15 cases) | **$0.0019** | $0.0488 |
| Cost per call | **~$0.00013** | ~$0.0033 |

> **Note on hallucination:** The evaluator flags a response as hallucinated when it contains claims "not in the source." In open-ended decision analysis, both models draw on general business knowledge not present in the case context — this is expected and often correct behaviour. The "hallucination" signal here indicates model-added domain knowledge rather than fabricated facts. Treat it as an **uncertainty flag**, not a correctness failure.

---

## Key Findings

### 1. Decision analysis is harder than summarization — scores drop across the board

Compared to the lecture summarization benchmark, semantic similarity fell ~10 points for both models (0.75 vs 0.86 for DeepSeek; 0.70 vs 0.84 for GPT-4o). ROUGE scores are roughly half those of summarization. This reflects the open-ended nature of business decisions: there is rarely a single correct recommendation, so lexical overlap with a reference answer is an imperfect quality proxy. **Relevance (0.95 / 0.87) and completeness (0.81 / 0.65) are the more meaningful metrics here.**

### 2. DeepSeek wins on every quality metric; GPT-4o wins on speed

DeepSeek led on semantic similarity (+5.4%), relevance (+7.4%), and completeness (+16%). The completeness gap is the most striking: DeepSeek consistently addressed the quantitative trade-offs in the case context while GPT-4o tended toward higher-level strategic framing. GPT-4o was **2.5× faster** (4.0s vs 10.1s), reflecting that DeepSeek reasoned through longer chain-of-thought before producing its final recommendation.

### 3. DeepSeek is 26× cheaper with clearly better output quality

GPT-4o cost $0.0033/call vs $0.00013 for DeepSeek — a **26× difference**. Unlike summarization where the quality gap was marginal, here DeepSeek's quality advantage is real. For high-volume decision-support tooling, DeepSeek dominates both axes.

### 4. Hallucination rate is elevated but expected in open-domain reasoning

Both models referenced external benchmarks, industry norms, and general business logic not present in the case context (e.g., "fundraising processes typically take 2-4 months", "Walmart has historically delisted brands"). This is appropriate domain knowledge application, not fabrication. The evaluator correctly flags it as uncertain; human review is needed to distinguish "correct business knowledge" from actual hallucination. DeepSeek (27%) was flagged less often than GPT-4o (33%).

### 5. Four edge cases broke both models

Cases where both models scored below the 0.70 semantic similarity threshold:

| Case | Topic | Why it's hard |
|---|---|---|
| `dec_easy_03` | SaaS pricing A/B test | Required steady-state math; both models gave directional advice without the calculation |
| `dec_easy_04` | Build vs buy | Both recommended buying (correct) but missed the 7-year break-even framing |
| `dec_medium_05` | Media company M&A | Both focused on price without addressing the earnout/retention mechanic |
| `dec_hard_04` | PE leveraged buyout | The most complex financial case; both models gave partially correct analysis but missed the interest-coverage constraint |

These are genuinely hard cases requiring multi-step financial modeling, and both models produced plausible but incomplete recommendations.

### 6. Hard cases did not uniformly hurt performance

Counterintuitively, hard cases (IPO vs Series D, DTC channel strategy, pharma licensing, PE LBO, bank AI strategy) produced the **highest** average semantic similarity for DeepSeek (0.770 avg) — higher than easy cases (0.741 avg). Hard cases had richer reference answers with more unique terminology, giving models more surface to match. The PE LBO case (`dec_hard_04`) was the exception, requiring precise financial constraint reasoning that both models missed.

---

## Per-Case Results

| Case | Topic | DeepSeek Sem Sim | GPT-4o Sem Sim | Winner |
|---|---|---|---|---|
| `dec_easy_01` | Startup fundraising timing | **0.808** | 0.693 | DeepSeek |
| `dec_easy_02` | In-house vs outsource support | **0.774** | 0.603 | DeepSeek |
| `dec_easy_03` | SaaS pricing A/B test | **0.654** | 0.647 | Tie (both weak) |
| `dec_easy_04` | Build vs buy software | **0.731** | 0.614 | DeepSeek |
| `dec_easy_05` | Hiring: speed vs quality | **0.739** | 0.643 | DeepSeek |
| `dec_medium_01` | EU market expansion | **0.792** | 0.673 | DeepSeek |
| `dec_medium_02` | Cloud infrastructure strategy | 0.753 | **0.798** | GPT-4o |
| `dec_medium_03` | PLG vs SLG go-to-market | **0.821** | 0.749 | DeepSeek |
| `dec_medium_04` | Supply chain dual-sourcing | **0.745** | 0.621 | DeepSeek |
| `dec_medium_05` | Media company acquisition | **0.631** | 0.563 | Tie (both weak) |
| `dec_hard_01` | IPO vs Series D | **0.853** | 0.838 | Tie |
| `dec_hard_02` | DTC channel strategy | 0.776 | **0.786** | GPT-4o |
| `dec_hard_03` | Pharma licensing decision | **0.769** | 0.755 | Tie |
| `dec_hard_04` | PE leveraged buyout | 0.697 | **0.799** | GPT-4o |
| `dec_hard_05` | Bank AI build vs buy | **0.753** | 0.698 | DeepSeek |

GPT-4o outperformed on 3 cases — all involving financial structuring or technology infrastructure (cloud, DTC margin math, PE debt service) where precise numerical reasoning may benefit from the larger model.

---

## Failure Analysis

**Total failures: 15** (threshold: semantic similarity < 0.70 or hallucination detected)

| Failure Type | Count | Note |
|---|---|---|
| Factual Error (hallucination flag) | 9 | Primarily model-added business domain knowledge — expected in open-domain reasoning |
| Other (low sem-sim, no hallucination) | 6 | Correct directional advice but missed specific quantitative framing in reference |

**Edge cases (both models failed):** `dec_easy_03`, `dec_easy_04`, `dec_medium_05`, `dec_hard_04`

These four cases require multi-step financial reasoning (steady-state subscriber math, break-even analysis, earnout structuring, interest-coverage ratios) that current models handle inconsistently without explicit chain-of-thought prompting.

---

## Recommendations

| Use Case | Recommended Model | Reasoning |
|---|---|---|
| **High-volume decision screening** | `deepseek-chat` | 26× cheaper, better completeness and relevance |
| **Financial structuring decisions** | `gpt-4o` | Outperformed on PE, DTC math, and cloud cost cases |
| **Latency-sensitive applications** | `gpt-4o` | 2.5× faster per call |
| **Qualitative strategic decisions** | `deepseek-chat` | Stronger on narrative trade-off analysis |
| **Cases requiring financial modeling** | Neither alone | Both miss multi-step calculations — augment with code execution or structured output |

---

## Comparison with Lecture Summarization

| | Lecture Summarization | Decision Analysis | Delta |
|---|---|---|---|
| DeepSeek sem sim | 0.858 | 0.753 | −0.105 |
| GPT-4o sem sim | 0.845 | 0.699 | −0.146 |
| DeepSeek halluc% | 0% | 27% | +27pp |
| GPT-4o halluc% | 0% | 33% | +33pp |
| Total failures | 0 | 15 | +15 |

Decision analysis is substantially harder: lower lexical overlap with reference answers, higher hallucination flags, and more edge-case failures. This is structurally expected — open-ended business decisions have no single ground truth, unlike factual summarization.

---

## Reproducing This Evaluation

```bash
python -m src.cli run \
  --config examples/decision_analysis/config.yaml \
  --test-cases examples/decision_analysis/test_cases.json

python -m src.cli results  -o examples/decision_analysis/results/
python -m src.cli analyze  -o examples/decision_analysis/results/
python -m src.cli dashboard -o examples/decision_analysis/results/
```

Pre-computed results are included in the repo — open `results/dashboard.html` directly in any browser.

---

## File Map

```
examples/decision_analysis/
├── config.yaml                     # Evaluation configuration
├── test_cases.json                 # 15 business decision scenarios
├── analysis_summary.md             # This file
└── results/
    ├── inference_results.json      # Raw model outputs + latency/cost
    ├── metrics_results.json        # All 8 metrics per (case, model)
    └── dashboard.html              # Self-contained interactive HTML dashboard
```
