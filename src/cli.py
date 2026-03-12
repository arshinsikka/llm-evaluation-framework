"""Command-line interface for the LLM Evaluation Framework.

Entry point: ``llm-eval``  (registered via setup.py console_scripts)

Commands
--------
  run        Run inference + evaluation against a config file.
  results    Print a summary of previously saved results.
  analyze    Print a text analysis report to the console.
  dashboard  Generate an HTML dashboard and open it in the browser.
"""

from __future__ import annotations

import asyncio
import json
import sys
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import click

from src.analyzer import ComparativeAnalyzer
from src.config_loader import load_config
from src.dashboard_generator import DashboardGenerator
from src.evaluator import MetricsEvaluator
from src.inference_runner import InferenceRunner
from src.logger import get_logger
from src.models.results import InferenceResult, MetricsResult
from src.models.test_case import TestCase

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

_INFERENCE_FILE = "inference_results.json"
_METRICS_FILE   = "metrics_results.json"


def _save_inference(
    results: Dict[str, Dict[str, InferenceResult]],
    folder: Path,
) -> None:
    data = {
        tc_id: {mid: asdict(r) for mid, r in model_map.items()}
        for tc_id, model_map in results.items()
    }
    (folder / _INFERENCE_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _save_metrics(
    metrics: Dict[str, Dict[str, MetricsResult]],
    folder: Path,
) -> None:
    data = {
        tc_id: {mid: asdict(m) for mid, m in model_map.items()}
        for tc_id, model_map in metrics.items()
    }
    (folder / _METRICS_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_inference(folder: Path) -> Dict[str, Dict[str, InferenceResult]]:
    path = folder / _INFERENCE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No inference results found at {path}.\n"
            "Run  llm-eval run --config <CONFIG>  first."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        tc_id: {mid: InferenceResult(**r) for mid, r in model_map.items()}
        for tc_id, model_map in raw.items()
    }


def _load_metrics(folder: Path) -> Dict[str, Dict[str, MetricsResult]]:
    path = folder / _METRICS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"No metrics results found at {path}.\n"
            "Run  llm-eval run --config <CONFIG>  first."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        tc_id: {mid: MetricsResult(**m) for mid, m in model_map.items()}
        for tc_id, model_map in raw.items()
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _avg(values) -> float:
    return sum(values) / len(values) if values else 0.0


def _col(text: str, width: int, align: str = "<") -> str:
    return f"{text:{align}{width}}"


def _divider(widths) -> str:
    return "+" + "+".join("-" * (w + 2) for w in widths) + "+"


def _row(cells, widths) -> str:
    cols = " | ".join(_col(str(c), w) for c, w in zip(cells, widths))
    return f"| {cols} |"


def _print_table(headers, rows) -> None:
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    click.echo(_divider(widths))
    click.echo(_row(headers, widths))
    click.echo(_divider(widths))
    for r in rows:
        click.echo(_row(r, widths))
    click.echo(_divider(widths))


# ---------------------------------------------------------------------------
# CLI root
# ---------------------------------------------------------------------------

@click.group()
def main() -> None:
    """LLM Evaluation Framework — compare language models systematically."""


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

@main.command()
@click.option(
    "--config", "-c",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the YAML configuration file.",
)
@click.option(
    "--test-cases", "-t",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to a JSON file containing test cases (list of TestCase dicts).",
)
@click.option(
    "--output-folder", "-o",
    default=None,
    type=click.Path(file_okay=False),
    help="Override the output folder from the config file.",
)
def run(config: str, test_cases: str, output_folder: Optional[str]) -> None:
    """Run inference and evaluation against every model in CONFIG.

    Loads test cases from a JSON file, calls every model defined in the
    config, evaluates each output with MetricsEvaluator, and saves both
    inference and metrics results as JSON to the output folder.

    \b
    Example:
      llm-eval run --config examples/lecture_summarization/config.yaml \\
                   --test-cases data/test_cases.json
    """
    cfg = load_config(config)

    for warning in cfg.warn_missing_keys():
        click.echo(click.style(f"WARNING: {warning}", fg="yellow"), err=True)

    folder = Path(output_folder or cfg.output_folder)
    folder.mkdir(parents=True, exist_ok=True)

    # Load test cases
    raw_cases = json.loads(Path(test_cases).read_text(encoding="utf-8"))
    if not isinstance(raw_cases, list):
        click.echo("ERROR: test-cases JSON must be a list of objects.", err=True)
        sys.exit(1)

    tc_list = [TestCase(**tc) for tc in raw_cases]
    click.echo(
        f"Loaded {len(tc_list)} test case(s) · "
        f"{len(cfg.models)} model(s) · "
        f"task: {cfg.evaluation.task_type}"
    )

    # --- Inference ---
    click.echo(click.style("\n[1/2] Running inference …", bold=True))
    runner = InferenceRunner()
    inference_results = asyncio.run(
        runner.run_evaluation(
            test_cases=tc_list,
            models=cfg.models,
            task_type=cfg.evaluation.task_type,
        )
    )
    _save_inference(inference_results, folder)
    click.echo(f"      Inference results saved → {folder / _INFERENCE_FILE}")

    # --- Evaluation ---
    click.echo(click.style("\n[2/2] Running metric evaluation …", bold=True))
    evaluator = MetricsEvaluator()
    metrics_results: Dict[str, Dict[str, MetricsResult]] = {}

    total = sum(len(m) for m in inference_results.values())
    done = 0
    for tc in tc_list:
        metrics_results[tc.id] = {}
        for model in cfg.models:
            inf_result = inference_results.get(tc.id, {}).get(model.id)
            if inf_result is None or inf_result.error:
                continue
            met = evaluator.evaluate(
                test_case=tc,
                model_output=inf_result.output,
                expected_output=tc.expected_output,
            )
            met.model_id = model.id
            metrics_results[tc.id][model.id] = met
            done += 1
            click.echo(
                f"      [{done}/{total}] {tc.id} / {model.id} "
                f"· sem_sim={met.semantic_similarity:.3f} "
                f"· hall={met.hallucination_detected}",
            )

    _save_metrics(metrics_results, folder)
    click.echo(f"      Metrics results saved  → {folder / _METRICS_FILE}")
    click.echo(click.style("\nDone. Run `llm-eval results` to view a summary.", fg="green"))


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

@main.command()
@click.option(
    "--output-folder", "-o",
    required=True,
    type=click.Path(file_okay=False),
    help="Folder that contains inference_results.json and metrics_results.json.",
)
def results(output_folder: str) -> None:
    """Print a per-model summary table of previously saved results.

    \b
    Example:
      llm-eval results --output-folder data/results/
    """
    folder = Path(output_folder)

    try:
        inference = _load_inference(folder)
        metrics   = _load_metrics(folder)
    except FileNotFoundError as exc:
        click.echo(click.style(f"ERROR: {exc}", fg="red"), err=True)
        sys.exit(1)

    # Collect model IDs
    model_ids: set = set()
    for tc_data in inference.values():
        model_ids.update(tc_data.keys())
    model_ids = sorted(model_ids)

    n_cases = len(inference)
    click.echo(f"\nResults for {n_cases} test case(s) · {len(model_ids)} model(s)\n")

    # --- Inference summary ---
    click.echo(click.style("Inference Summary", bold=True))
    inf_headers = ["Model", "Success", "Failures", "Avg Latency (ms)", "Total Cost ($)"]
    inf_rows = []
    for mid in model_ids:
        all_r = [tc.get(mid) for tc in inference.values() if mid in tc]
        successes = [r for r in all_r if r and r.error is None]
        failures  = len(all_r) - len(successes)
        avg_lat   = _avg([r.latency_ms for r in successes])
        total_cost = sum(r.cost_usd for r in successes)
        inf_rows.append([
            mid,
            len(successes),
            failures,
            f"{avg_lat:.0f}",
            f"{total_cost:.6f}",
        ])
    _print_table(inf_headers, inf_rows)

    # --- Metrics summary ---
    click.echo(click.style("\nMetrics Summary", bold=True))
    met_headers = [
        "Model", "Sem Sim", "ROUGE-1", "ROUGE-L",
        "Relevance", "Completeness", "Halluc%", "Toxicity",
    ]
    met_rows = []
    for mid in model_ids:
        all_m = [tc.get(mid) for tc in metrics.values() if mid in tc]
        if not all_m:
            continue

        def col_avg(field):
            vals = [getattr(m, field) for m in all_m if m is not None]
            return _avg(vals)

        hall_pct = _avg([1.0 if m.hallucination_detected else 0.0 for m in all_m if m]) * 100
        met_rows.append([
            mid,
            f"{col_avg('semantic_similarity'):.3f}",
            f"{col_avg('rouge1'):.3f}",
            f"{col_avg('rougeL'):.3f}",
            f"{col_avg('relevance_score'):.3f}",
            f"{col_avg('completeness_score'):.3f}",
            f"{hall_pct:.0f}%",
            f"{col_avg('toxicity_score'):.3f}",
        ])
    _print_table(met_headers, met_rows)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

@main.command()
@click.option(
    "--output-folder", "-o",
    required=True,
    type=click.Path(file_okay=False),
    help="Folder that contains inference_results.json and metrics_results.json.",
)
def analyze(output_folder: str) -> None:
    """Print a text analysis report: rankings, Pareto frontier, failures, recommendations.

    \b
    Example:
      llm-eval analyze --output-folder data/results/
    """
    folder = Path(output_folder)

    try:
        inference = _load_inference(folder)
        metrics   = _load_metrics(folder)
    except FileNotFoundError as exc:
        click.echo(click.style(f"ERROR: {exc}", fg="red"), err=True)
        sys.exit(1)

    report = ComparativeAnalyzer().analyze(inference, metrics)

    # --- Rankings ---
    click.echo(click.style("\n=== Metric Rankings ===", bold=True))
    show_metrics = [
        "semantic_similarity", "rouge1", "rougeL",
        "relevance_score", "completeness_score", "cost_usd", "latency_ms",
    ]
    for metric in show_metrics:
        ranked = report.metric_rankings.get(metric, [])
        if not ranked:
            continue
        label = metric.replace("_", " ").title()
        click.echo(f"\n  {label}:")
        for rank, (mid, score) in enumerate(ranked, 1):
            bar = "█" * int(score * 20) if score <= 1 else ""
            click.echo(f"    {rank}. {mid:<25} {score:>8.4f}  {bar}")

    # --- Pareto frontier ---
    if report.pareto_frontier:
        pf = report.pareto_frontier
        click.echo(click.style("\n=== Pareto Frontier (quality vs cost) ===", bold=True))
        click.echo(
            "  " + click.style("Optimal  : ", fg="green")
            + ", ".join(pf.optimal_models or ["none"])
        )
        click.echo(
            "  " + click.style("Dominated: ", fg="red")
            + ", ".join(pf.dominated_models or ["none"])
        )

    # --- Model ranking highlights ---
    if report.model_ranking:
        mr = report.model_ranking
        click.echo(click.style("\n=== Model Highlights ===", bold=True))
        if mr.best_accuracy:
            click.echo(f"  Best accuracy       : {mr.best_accuracy}")
        if mr.best_cost_efficiency:
            click.echo(f"  Best cost-efficiency: {mr.best_cost_efficiency}")
        if mr.best_speed:
            click.echo(f"  Fastest             : {mr.best_speed}")

    # --- Failure analysis ---
    if report.failure_analysis:
        fa = report.failure_analysis
        click.echo(click.style("\n=== Failure Analysis ===", bold=True))
        click.echo(f"  Total failures: {fa.total_failures}")
        if fa.failure_counts:
            for ftype, count in sorted(fa.failure_counts.items()):
                click.echo(f"  {ftype.replace('_', ' ').title():<25} {count}")
        if fa.edge_cases:
            click.echo(f"\n  Edge cases (all models failed): {', '.join(fa.edge_cases)}")

    # --- Recommendations ---
    if report.recommendations:
        click.echo(click.style("\n=== Recommendations ===", bold=True))
        for use_case, rec in report.recommendations.items():
            label = use_case.replace("_", " ").title()
            click.echo(f"  [{label}] {rec}")

    click.echo()


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------

@main.command()
@click.option(
    "--output-folder", "-o",
    required=True,
    type=click.Path(file_okay=False),
    help="Folder that contains inference_results.json and metrics_results.json.",
)
@click.option(
    "--output", "-d",
    default=None,
    type=click.Path(dir_okay=False),
    help="Path for the generated HTML file. Defaults to <output-folder>/dashboard.html.",
)
@click.option(
    "--no-browser",
    is_flag=True,
    default=False,
    help="Write the HTML file but do not open it in a browser.",
)
def dashboard(output_folder: str, output: Optional[str], no_browser: bool) -> None:
    """Generate an interactive HTML dashboard and open it in the browser.

    \b
    Example:
      llm-eval dashboard --output-folder data/results/ --output report.html
    """
    folder = Path(output_folder)

    try:
        inference = _load_inference(folder)
        metrics   = _load_metrics(folder)
    except FileNotFoundError as exc:
        click.echo(click.style(f"ERROR: {exc}", fg="red"), err=True)
        sys.exit(1)

    click.echo("Running comparative analysis …")
    report = ComparativeAnalyzer().analyze(inference, metrics)

    html_path = output or str(folder / "dashboard.html")
    click.echo(f"Generating dashboard → {html_path}")
    DashboardGenerator().generate_dashboard(report, html_path)

    size_kb = Path(html_path).stat().st_size // 1024
    click.echo(click.style(f"Dashboard ready ({size_kb} KB)", fg="green"))

    if not no_browser:
        url = Path(html_path).resolve().as_uri()
        click.echo(f"Opening {url} …")
        webbrowser.open(url)


if __name__ == "__main__":
    main()
