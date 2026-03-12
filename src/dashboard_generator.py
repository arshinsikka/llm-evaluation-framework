"""Generate a self-contained HTML evaluation dashboard using Plotly.

Usage::

    from src.dashboard_generator import DashboardGenerator

    generator = DashboardGenerator()
    generator.generate_dashboard(
        analysis_report=report,
        output_path="data/results/dashboard.html",
    )
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.logger import get_logger
from src.models.analysis import AnalysisReport

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Colour palette (consistent across charts)
# ---------------------------------------------------------------------------

_PALETTE = [
    "#4C78A8", "#F58518", "#E45756", "#72B7B2",
    "#54A24B", "#EECA3B", "#B279A2", "#FF9DA6",
]

_QUALITY_METRICS = [
    "semantic_similarity", "rouge1", "rouge2",
    "rougeL", "relevance_score", "completeness_score",
]

_METRIC_LABELS: Dict[str, str] = {
    "semantic_similarity": "Semantic Sim.",
    "rouge1":              "ROUGE-1",
    "rouge2":              "ROUGE-2",
    "rougeL":              "ROUGE-L",
    "relevance_score":     "Relevance",
    "completeness_score":  "Completeness",
    "toxicity_score":      "Toxicity",
    "hallucination_rate":  "Hallucination Rate",
    "cost_usd":            "Avg Cost (USD)",
    "latency_ms":          "Avg Latency (ms)",
}


def _label(metric: str) -> str:
    return _METRIC_LABELS.get(metric, metric.replace("_", " ").title())


def _colour(idx: int) -> str:
    return _PALETTE[idx % len(_PALETTE)]


def _model_colour_map(models: List[str]) -> Dict[str, str]:
    return {m: _colour(i) for i, m in enumerate(models)}


# ---------------------------------------------------------------------------
# Individual chart builders
# ---------------------------------------------------------------------------

def _chart_metric_rankings(report: AnalysisReport) -> go.Figure:
    """Grouped bar chart: models on X, score on Y, one bar group per metric."""
    models = report.models_evaluated
    colour = _model_colour_map(models)

    fig = go.Figure()
    metrics = [m for m in _QUALITY_METRICS if m in report.metric_rankings]

    # One bar trace per model
    for mid in models:
        scores = []
        for metric in metrics:
            ranked = dict(report.metric_rankings.get(metric, []))
            scores.append(ranked.get(mid, 0.0))

        fig.add_trace(go.Bar(
            name=mid,
            x=[_label(m) for m in metrics],
            y=scores,
            marker_color=colour[mid],
            text=[f"{s:.3f}" for s in scores],
            textposition="outside",
        ))

    fig.update_layout(
        title="Metric Rankings by Model",
        barmode="group",
        xaxis_title="Metric",
        yaxis_title="Score (0–1)",
        yaxis_range=[0, 1.15],
        legend_title="Model",
        template="plotly_white",
    )
    return fig


def _chart_quality_vs_cost(report: AnalysisReport) -> go.Figure:
    """Scatter: cost on X, quality on Y, marker size = latency."""
    models = report.models_evaluated
    colour = _model_colour_map(models)

    quality = report.average_accuracy
    cost    = report.average_cost
    latency = report.average_latency

    # Normalise latency to a sane marker-size range [10, 50]
    lat_vals = [latency.get(m, 1) for m in models]
    lat_min, lat_max = min(lat_vals), max(lat_vals)
    lat_range = lat_max - lat_min if lat_max != lat_min else 1

    def _size(m: str) -> float:
        return 10 + 40 * (latency.get(m, lat_min) - lat_min) / lat_range

    fig = go.Figure()
    for mid in models:
        fig.add_trace(go.Scatter(
            x=[cost.get(mid, 0)],
            y=[quality.get(mid, 0)],
            mode="markers+text",
            name=mid,
            text=[mid],
            textposition="top center",
            marker=dict(
                size=_size(mid),
                color=colour[mid],
                line=dict(width=1, color="white"),
                opacity=0.85,
            ),
            hovertemplate=(
                f"<b>{mid}</b><br>"
                "Cost: $%{x:.6f}<br>"
                "Quality: %{y:.3f}<br>"
                f"Latency: {latency.get(mid, 0):.0f} ms<extra></extra>"
            ),
        ))

    fig.update_layout(
        title="Quality vs Cost  (bubble size = latency)",
        xaxis_title="Average Cost (USD)",
        yaxis_title="Average Quality Score",
        showlegend=True,
        legend_title="Model",
        template="plotly_white",
    )
    return fig


def _chart_quality_vs_latency(report: AnalysisReport) -> go.Figure:
    """Scatter: latency on X, quality on Y, colour encodes cost."""
    models = report.models_evaluated
    quality = report.average_accuracy
    latency = report.average_latency
    cost    = report.average_cost

    xs = [latency.get(m, 0) for m in models]
    ys = [quality.get(m, 0) for m in models]
    cs = [cost.get(m, 0)    for m in models]

    fig = go.Figure(go.Scatter(
        x=xs,
        y=ys,
        mode="markers+text",
        text=models,
        textposition="top center",
        marker=dict(
            size=16,
            color=cs,
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Cost (USD)"),
            line=dict(width=1, color="white"),
        ),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Latency: %{x:.0f} ms<br>"
            "Quality: %{y:.3f}<br>"
            "Cost: $%{marker.color:.6f}<extra></extra>"
        ),
    ))

    fig.update_layout(
        title="Quality vs Latency  (colour = cost)",
        xaxis_title="Average Latency (ms)",
        yaxis_title="Average Quality Score",
        template="plotly_white",
    )
    return fig


def _chart_pareto_frontier(report: AnalysisReport) -> go.Figure:
    """Quality/cost scatter with Pareto-optimal models highlighted."""
    if report.pareto_frontier is None:
        fig = go.Figure()
        fig.update_layout(title="Pareto Frontier (no data)")
        return fig

    pf = report.pareto_frontier
    optimal   = set(pf.optimal_models)
    dominated = set(pf.dominated_models)
    points    = pf.quality_cost_tradeoff  # {model: (quality, cost)}

    def _add_group(label: str, mids: List[str], symbol: str, colour: str) -> None:
        xs, ys, texts = [], [], []
        for mid in mids:
            if mid in points:
                q, c = points[mid]
                xs.append(c)
                ys.append(q)
                texts.append(mid)
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                mode="markers+text",
                name=label,
                text=texts,
                textposition="top center",
                marker=dict(size=14, symbol=symbol, color=colour,
                            line=dict(width=1, color="white")),
                hovertemplate="<b>%{text}</b><br>Cost: $%{x:.6f}<br>Quality: %{y:.3f}<extra></extra>",
            ))

    fig = go.Figure()
    _add_group("Pareto-Optimal", list(optimal),   "star",   "#2ECC71")
    _add_group("Dominated",      list(dominated),  "circle", "#E74C3C")

    # Draw the Pareto frontier step-line (sorted by cost ascending)
    frontier_pts = sorted(
        [(c, q) for mid, (q, c) in points.items() if mid in optimal],
    )
    if len(frontier_pts) > 1:
        fx = [p[0] for p in frontier_pts]
        fy = [p[1] for p in frontier_pts]
        fig.add_trace(go.Scatter(
            x=fx, y=fy,
            mode="lines",
            name="Frontier",
            line=dict(color="#2ECC71", dash="dash", width=1.5),
            showlegend=True,
        ))

    fig.update_layout(
        title="Pareto Frontier — Quality vs Cost",
        xaxis_title="Average Cost (USD)",
        yaxis_title="Average Quality Score",
        legend_title="Status",
        template="plotly_white",
    )
    return fig


def _chart_failure_distribution(report: AnalysisReport) -> go.Figure:
    """Stacked bar chart: failure type on X, count on Y, stacked by model."""
    if report.failure_analysis is None:
        fig = go.Figure()
        fig.update_layout(title="Failure Distribution (no data)")
        return fig

    fa      = report.failure_analysis
    models  = report.models_evaluated
    colour  = _model_colour_map(models)

    # Collect all failure types that appear
    all_types: List[str] = sorted(fa.failure_counts.keys())
    if not all_types:
        fig = go.Figure()
        fig.update_layout(title="Failure Distribution (no failures detected)")
        return fig

    fig = go.Figure()
    for mid in models:
        model_counts = fa.model_failure_matrix.get(mid, {})
        ys = [model_counts.get(ft, 0) for ft in all_types]
        if any(y > 0 for y in ys):
            fig.add_trace(go.Bar(
                name=mid,
                x=[ft.replace("_", " ").title() for ft in all_types],
                y=ys,
                marker_color=colour[mid],
                text=ys,
                textposition="inside",
            ))

    fig.update_layout(
        title="Failure Distribution by Type and Model",
        barmode="stack",
        xaxis_title="Failure Type",
        yaxis_title="Count",
        legend_title="Model",
        template="plotly_white",
    )
    return fig


def _chart_performance_table(report: AnalysisReport) -> go.Figure:
    """Plotly table with all metrics side-by-side."""
    models = report.models_evaluated

    display_metrics = [
        ("semantic_similarity", True),
        ("rouge1",              True),
        ("rouge2",              True),
        ("rougeL",              True),
        ("relevance_score",     True),
        ("completeness_score",  True),
        ("hallucination_rate",  False),  # lower is better
        ("toxicity_score",      False),
        ("cost_usd",            False),
        ("latency_ms",          False),
    ]

    headers = ["Model"] + [_label(m) for m, _ in display_metrics]
    rows: List[List] = []

    for mid in models:
        row = [mid]
        for metric, higher_better in display_metrics:
            if metric in ("cost_usd", "latency_ms"):
                src = report.average_cost if metric == "cost_usd" else report.average_latency
                val = src.get(mid, 0.0)
                row.append(f"{val:.4f}" if metric == "cost_usd" else f"{val:.0f}")
            else:
                ranked = dict(report.metric_rankings.get(metric, []))
                val = ranked.get(mid, 0.0)
                row.append(f"{val:.4f}")
        rows.append(row)

    # Transpose: columns = list of per-column values
    col_data = [[row[i] for row in rows] for i in range(len(headers))]

    # Colour-code cells: green for best on higher-is-better cols, red for worst
    cell_colours: List[List[str]] = []
    for i, (metric, higher_better) in enumerate(display_metrics, start=1):
        col_vals = []
        try:
            numeric = [float(r[i]) for r in rows]
            best  = max(numeric) if higher_better else min(numeric)
            worst = min(numeric) if higher_better else max(numeric)
        except (ValueError, IndexError):
            best = worst = None

        for r in rows:
            try:
                v = float(r[i])
                if best is not None and v == best and len(set(numeric)) > 1:
                    col_vals.append("rgba(46,204,113,0.25)")
                elif worst is not None and v == worst and len(set(numeric)) > 1:
                    col_vals.append("rgba(231,76,60,0.15)")
                else:
                    col_vals.append("white")
            except (ValueError, IndexError):
                col_vals.append("white")
        cell_colours.append(col_vals)

    # First column (model names) — neutral
    cell_colours.insert(0, ["#F4F6F7"] * len(rows))

    fig = go.Figure(go.Table(
        header=dict(
            values=headers,
            fill_color="#2C3E50",
            font=dict(color="white", size=12),
            align="center",
            height=32,
        ),
        cells=dict(
            values=col_data,
            fill_color=cell_colours,
            align="center",
            font=dict(size=11),
            height=28,
        ),
    ))

    fig.update_layout(
        title="Model Performance Table",
        template="plotly_white",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
  <link
    rel="stylesheet"
    href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css"
    integrity="sha384-T3c6CoIi6uLrA9TneNEoa7RxnatzjcDSCmG1MXxSR1GAsXEV/Dwwykc2MPK8M2HN"
    crossorigin="anonymous">
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js" charset="utf-8"></script>
  <style>
    body {{ background: #F8F9FA; }}
    .hero {{ background: linear-gradient(135deg, #2C3E50, #4C78A8); color: #fff;
             padding: 2rem 0; margin-bottom: 2rem; }}
    .chart-card {{ background: #fff; border-radius: 8px;
                   box-shadow: 0 2px 8px rgba(0,0,0,.08);
                   padding: 1rem; margin-bottom: 1.5rem; }}
    .chart-card h5 {{ color: #2C3E50; margin-bottom: .75rem; font-weight: 600; }}
    .badge-optimal {{ background: #2ECC71; }}
    .badge-dominated {{ background: #E74C3C; }}
    .rec-card {{ border-left: 4px solid #4C78A8; padding: .6rem 1rem;
                 background: #fff; border-radius: 4px;
                 box-shadow: 0 1px 4px rgba(0,0,0,.06); }}
    #export-btn {{ position: fixed; bottom: 1.5rem; right: 1.5rem;
                   z-index: 999; box-shadow: 0 4px 12px rgba(0,0,0,.25); }}
  </style>
</head>
<body>

<!-- Hero -->
<div class="hero">
  <div class="container">
    <h1 class="mb-1">LLM Evaluation Dashboard</h1>
    <p class="mb-0 opacity-75">{subtitle}</p>
  </div>
</div>

<!-- Summary cards -->
<div class="container mb-4">
  <div class="row g-3">
    <div class="col-sm-6 col-md-3">
      <div class="card text-center shadow-sm">
        <div class="card-body">
          <div class="fs-2 fw-bold text-primary">{n_models}</div>
          <div class="text-muted small">Models Evaluated</div>
        </div>
      </div>
    </div>
    <div class="col-sm-6 col-md-3">
      <div class="card text-center shadow-sm">
        <div class="card-body">
          <div class="fs-2 fw-bold text-success">{n_cases}</div>
          <div class="text-muted small">Test Cases</div>
        </div>
      </div>
    </div>
    <div class="col-sm-6 col-md-3">
      <div class="card text-center shadow-sm">
        <div class="card-body">
          <div class="fs-2 fw-bold text-warning">{n_failures}</div>
          <div class="text-muted small">Total Failures</div>
        </div>
      </div>
    </div>
    <div class="col-sm-6 col-md-3">
      <div class="card text-center shadow-sm">
        <div class="card-body">
          <div class="fs-2 fw-bold text-info">{n_optimal}</div>
          <div class="text-muted small">Pareto-Optimal</div>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Charts -->
<div class="container">

  <!-- Row 1: Metric Rankings -->
  <div class="chart-card">
    <h5>Metric Rankings</h5>
    <div id="chart-rankings"></div>
  </div>

  <!-- Row 2: Scatter charts -->
  <div class="row g-3">
    <div class="col-lg-6">
      <div class="chart-card h-100">
        <h5>Quality vs Cost</h5>
        <div id="chart-qc"></div>
      </div>
    </div>
    <div class="col-lg-6">
      <div class="chart-card h-100">
        <h5>Quality vs Latency</h5>
        <div id="chart-ql"></div>
      </div>
    </div>
  </div>

  <!-- Row 3: Pareto + Failures -->
  <div class="row g-3 mt-0">
    <div class="col-lg-6">
      <div class="chart-card h-100">
        <h5>Pareto Frontier</h5>
        {pareto_badges}
        <div id="chart-pareto"></div>
      </div>
    </div>
    <div class="col-lg-6">
      <div class="chart-card h-100">
        <h5>Failure Distribution</h5>
        <div id="chart-failures"></div>
      </div>
    </div>
  </div>

  <!-- Row 4: Performance Table -->
  <div class="chart-card mt-3">
    <h5>Model Performance Table
      <span class="text-muted small ms-2 fw-normal">
        (green = best, red = worst per column)
      </span>
    </h5>
    <div id="chart-table"></div>
  </div>

  <!-- Recommendations -->
  {recommendations_html}

</div><!-- /container -->

<!-- Export button -->
<button id="export-btn" class="btn btn-dark btn-lg rounded-pill px-4">
  ⬇ Export All Charts as PNG
</button>

<!-- Plotly chart data & rendering -->
<script>
const charts = [
  {{ divId: "chart-rankings", data: {rankings_json} }},
  {{ divId: "chart-qc",       data: {qc_json} }},
  {{ divId: "chart-ql",       data: {ql_json} }},
  {{ divId: "chart-pareto",   data: {pareto_json} }},
  {{ divId: "chart-failures", data: {failures_json} }},
  {{ divId: "chart-table",    data: {table_json} }},
];

const defaultLayout = {{
  font: {{ family: "system-ui, sans-serif", size: 12 }},
  margin: {{ t: 50, l: 50, r: 20, b: 50 }},
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor:  "rgba(0,0,0,0)",
}};

charts.forEach(c => {{
  const spec   = c.data;
  const layout = Object.assign({{}}, defaultLayout, spec.layout || {{}});
  Plotly.newPlot(c.divId, spec.data, layout, {{responsive: true}});
}});

// Export all charts
document.getElementById("export-btn").addEventListener("click", () => {{
  charts.forEach((c, i) => {{
    Plotly.downloadImage(document.getElementById(c.divId), {{
      format: "png",
      width:  1200,
      height: 600,
      filename: `chart-${{i+1}}-${{c.divId}}`,
    }});
  }});
}});
</script>
</body>
</html>
"""


def _fig_to_json(fig: go.Figure) -> str:
    """Serialise a Figure to a JSON string suitable for Plotly.newPlot()."""
    return json.dumps(fig.to_dict(), default=str)


def _pareto_badges(report: AnalysisReport) -> str:
    if report.pareto_frontier is None:
        return ""
    parts: List[str] = []
    for m in report.pareto_frontier.optimal_models:
        parts.append(
            f'<span class="badge badge-optimal me-1 mb-2">{m}</span>'
        )
    for m in report.pareto_frontier.dominated_models:
        parts.append(
            f'<span class="badge badge-dominated me-1 mb-2">{m}</span>'
        )
    return "<div class='mb-2'>" + "".join(parts) + "</div>" if parts else ""


def _recommendations_html(report: AnalysisReport) -> str:
    if not report.recommendations:
        return ""
    items = "".join(
        f'<div class="rec-card mb-2">'
        f'<span class="fw-semibold text-capitalize">{k.replace("_", " ")}</span>'
        f' &mdash; {v}</div>'
        for k, v in report.recommendations.items()
    )
    return (
        '<div class="chart-card mt-3">'
        '<h5>Recommendations</h5>'
        f'{items}'
        '</div>'
    )


# ---------------------------------------------------------------------------
# DashboardGenerator
# ---------------------------------------------------------------------------

class DashboardGenerator:
    """Build and write a self-contained HTML evaluation dashboard."""

    def generate_dashboard(
        self,
        analysis_report: AnalysisReport,
        output_path: str,
    ) -> None:
        """Render all charts and write the dashboard HTML.

        Args:
            analysis_report: Populated :class:`AnalysisReport` from
                             :class:`ComparativeAnalyzer`.
            output_path:     Destination file path (will be created if needed).
        """
        report = analysis_report
        log.info("Building dashboard for '%s' …", report.evaluation_name)

        # Build figures
        fig_rankings = _chart_metric_rankings(report)
        fig_qc       = _chart_quality_vs_cost(report)
        fig_ql       = _chart_quality_vs_latency(report)
        fig_pareto   = _chart_pareto_frontier(report)
        fig_failures = _chart_failure_distribution(report)
        fig_table    = _chart_performance_table(report)

        # Summary numbers
        n_failures = (
            report.failure_analysis.total_failures
            if report.failure_analysis else 0
        )
        n_optimal = (
            len(report.pareto_frontier.optimal_models)
            if report.pareto_frontier else 0
        )

        subtitle = (
            f"{report.evaluation_name} · "
            f"{report.total_test_cases} test cases · "
            f"{len(report.models_evaluated)} models"
        )

        html = _HTML_TEMPLATE.format(
            title=f"LLM Dashboard — {report.evaluation_name}",
            subtitle=subtitle,
            n_models=len(report.models_evaluated),
            n_cases=report.total_test_cases,
            n_failures=n_failures,
            n_optimal=n_optimal,
            pareto_badges=_pareto_badges(report),
            recommendations_html=_recommendations_html(report),
            rankings_json=_fig_to_json(fig_rankings),
            qc_json=_fig_to_json(fig_qc),
            ql_json=_fig_to_json(fig_ql),
            pareto_json=_fig_to_json(fig_pareto),
            failures_json=_fig_to_json(fig_failures),
            table_json=_fig_to_json(fig_table),
        )

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")

        size_kb = out.stat().st_size // 1024
        log.info("Dashboard written → %s  (%d KB)", out, size_kb)
