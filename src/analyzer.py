"""Comparative analysis of LLM evaluation results.

Usage::

    from src.analyzer import ComparativeAnalyzer

    analyzer = ComparativeAnalyzer()
    report = analyzer.analyze(
        results=inference_results,   # Dict[test_case_id, Dict[model_id, InferenceResult]]
        metrics=eval_metrics,        # Dict[test_case_id, Dict[model_id, MetricsResult]]
    )
    print(report.recommendations)
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from src.logger import get_logger
from src.models.analysis import (
    AnalysisReport,
    FailureReport,
    ModelRanking,
    ParetoParetoFrontier,
)
from src.models.results import InferenceResult, MetricsResult

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

_FAILURE_THRESHOLD = 0.7       # semantic_similarity below this → failure
_LOW_SEM_SIM = 0.5             # also flags FACTUAL_ERROR
_LOW_COMPLETENESS = 0.5        # flags MISSING_KEY_POINTS
_LOW_RELEVANCE = 0.5           # flags POOR_STRUCTURE


# ---------------------------------------------------------------------------
# FailureType (plan-specified 4-type enum, separate from analysis.FailureType)
# ---------------------------------------------------------------------------

class FailureType(Enum):
    MISSING_KEY_POINTS = "missing_key_points"   # incomplete answer
    FACTUAL_ERROR      = "factual_error"         # hallucination or wrong facts
    POOR_STRUCTURE     = "poor_structure"        # disorganised or unclear output
    OTHER              = "other"                 # doesn't fit above


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _avg(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _quality_score(m: MetricsResult) -> float:
    """Single quality number used for Pareto and ranking (accuracy average)."""
    return (m.semantic_similarity + m.rouge1 + m.rouge2 + m.rougeL) / 4


def _is_failure(m: MetricsResult) -> bool:
    return m.semantic_similarity < _FAILURE_THRESHOLD or m.hallucination_detected


def _classify(m: MetricsResult) -> FailureType:
    """Heuristic failure classification — no LLM calls."""
    if m.hallucination_detected or m.semantic_similarity < _LOW_SEM_SIM:
        return FailureType.FACTUAL_ERROR
    if m.completeness_score < _LOW_COMPLETENESS:
        return FailureType.MISSING_KEY_POINTS
    if m.relevance_score < _LOW_RELEVANCE:
        return FailureType.POOR_STRUCTURE
    return FailureType.OTHER


def _pareto_optimal(
    points: Dict[str, Tuple[float, float]],
) -> Tuple[List[str], List[str]]:
    """Compute Pareto frontier for (quality, cost_or_latency) pairs.

    x = quality   → higher is better
    y = cost/lat  → lower is better

    Returns (optimal_ids, dominated_ids).
    A model is dominated if another model has >= quality AND <= cost AND
    is strictly better on at least one axis.
    """
    optimal: List[str] = []
    dominated: List[str] = []

    ids = list(points.keys())
    for mid in ids:
        qx, cy = points[mid]
        is_dominated = any(
            points[other][0] >= qx
            and points[other][1] <= cy
            and (points[other][0] > qx or points[other][1] < cy)
            for other in ids
            if other != mid
        )
        (dominated if is_dominated else optimal).append(mid)

    return optimal, dominated


# ---------------------------------------------------------------------------
# ComparativeAnalyzer
# ---------------------------------------------------------------------------

class ComparativeAnalyzer:
    """Produce a comparative :class:`AnalysisReport` from evaluation data.

    Args:
        evaluation_name: Label for the report (default "evaluation").
    """

    def __init__(self, evaluation_name: str = "evaluation") -> None:
        self._evaluation_name = evaluation_name

    def analyze(
        self,
        results: Dict[str, Dict[str, InferenceResult]],
        metrics: Dict[str, Dict[str, MetricsResult]],
    ) -> AnalysisReport:
        """Run all analysis steps and return an :class:`AnalysisReport`.

        Args:
            results: ``{test_case_id: {model_id: InferenceResult}}``
            metrics: ``{test_case_id: {model_id: MetricsResult}}``
        """
        model_ids = self._collect_model_ids(results, metrics)
        if not model_ids:
            raise ValueError("No model results found in the provided data.")

        total_cases = len(results)

        # ---- a) Average scores per metric per model -------------------------
        avg_metrics = self._average_metrics(metrics, model_ids)
        avg_cost    = self._average_inference_stat(results, model_ids, "cost_usd")
        avg_latency = self._average_inference_stat(results, model_ids, "latency_ms")

        # ---- b) Rank models by each metric ----------------------------------
        metric_rankings = self._build_metric_rankings(avg_metrics, avg_cost, avg_latency)

        # ---- c/d) Pareto frontiers ------------------------------------------
        avg_quality = {mid: _avg([avg_metrics[mid].get("semantic_similarity", 0),
                                  avg_metrics[mid].get("rouge1", 0),
                                  avg_metrics[mid].get("rouge2", 0),
                                  avg_metrics[mid].get("rougeL", 0)])
                       for mid in model_ids}

        qc_points  = {mid: (avg_quality[mid], avg_cost[mid])    for mid in model_ids}
        ql_points  = {mid: (avg_quality[mid], avg_latency[mid]) for mid in model_ids}

        qc_optimal, qc_dominated = _pareto_optimal(qc_points)
        ql_optimal, ql_dominated = _pareto_optimal(ql_points)

        # Union of both frontiers as overall optimal set
        overall_optimal = list(dict.fromkeys(qc_optimal + ql_optimal))
        overall_dominated = [m for m in model_ids if m not in overall_optimal]

        pareto = ParetoParetoFrontier(
            optimal_models=overall_optimal,
            quality_cost_tradeoff=qc_points,
            quality_latency_tradeoff=ql_points,
            dominated_models=overall_dominated,
        )

        # ---- e/f) Failure analysis ------------------------------------------
        failure_report = self._build_failure_report(metrics)

        # ---- Model ranking object -------------------------------------------
        model_ranking = self._build_model_ranking(
            metric_rankings, avg_quality, avg_cost, avg_latency
        )

        # ---- g) Recommendations --------------------------------------------
        recommendations = self._generate_recommendations(
            model_ranking, pareto, avg_quality, avg_cost, avg_latency
        )

        return AnalysisReport(
            evaluation_name=self._evaluation_name,
            total_test_cases=total_cases,
            models_evaluated=model_ids,
            metric_rankings=metric_rankings,
            model_ranking=model_ranking,
            pareto_frontier=pareto,
            failure_analysis=failure_report,
            recommendations=recommendations,
            average_accuracy={mid: avg_quality[mid] for mid in model_ids},
            average_cost=avg_cost,
            average_latency=avg_latency,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_model_ids(
        results: Dict[str, Dict[str, InferenceResult]],
        metrics: Dict[str, Dict[str, MetricsResult]],
    ) -> List[str]:
        ids: set = set()
        for tc_data in results.values():
            ids.update(tc_data.keys())
        for tc_data in metrics.values():
            ids.update(tc_data.keys())
        return sorted(ids)

    @staticmethod
    def _average_metrics(
        metrics: Dict[str, Dict[str, MetricsResult]],
        model_ids: List[str],
    ) -> Dict[str, Dict[str, float]]:
        """Return {model_id: {metric_name: avg_value}}."""
        accum: Dict[str, Dict[str, List[float]]] = {mid: {} for mid in model_ids}

        scalar_fields = [
            "semantic_similarity", "rouge1", "rouge2", "rougeL",
            "toxicity_score", "relevance_score", "completeness_score",
        ]

        for tc_data in metrics.values():
            for mid, m in tc_data.items():
                if mid not in accum:
                    continue
                for field in scalar_fields:
                    accum[mid].setdefault(field, []).append(getattr(m, field))
                # hallucination as 0/1 float
                accum[mid].setdefault("hallucination_rate", []).append(
                    1.0 if m.hallucination_detected else 0.0
                )

        return {
            mid: {k: _avg(v) for k, v in field_lists.items()}
            for mid, field_lists in accum.items()
        }

    @staticmethod
    def _average_inference_stat(
        results: Dict[str, Dict[str, InferenceResult]],
        model_ids: List[str],
        field: str,
    ) -> Dict[str, float]:
        accum: Dict[str, List[float]] = {mid: [] for mid in model_ids}
        for tc_data in results.values():
            for mid, r in tc_data.items():
                if mid in accum and r.error is None:
                    accum[mid].append(getattr(r, field))
        return {mid: _avg(vals) for mid, vals in accum.items()}

    @staticmethod
    def _build_metric_rankings(
        avg_metrics: Dict[str, Dict[str, float]],
        avg_cost: Dict[str, float],
        avg_latency: Dict[str, float],
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Return {metric_name: [(model_id, score), ...]} sorted best-first."""
        all_metrics: Dict[str, Dict[str, float]] = {}

        # Gather scalar model metrics
        for mid, m in avg_metrics.items():
            for metric, val in m.items():
                all_metrics.setdefault(metric, {})[mid] = val

        all_metrics["cost_usd"]    = avg_cost
        all_metrics["latency_ms"]  = avg_latency

        # Metrics where lower is better → invert sort
        lower_is_better = {"toxicity_score", "hallucination_rate",
                           "cost_usd", "latency_ms"}

        rankings: Dict[str, List[Tuple[str, float]]] = {}
        for metric, model_scores in all_metrics.items():
            reverse = metric not in lower_is_better
            rankings[metric] = sorted(
                model_scores.items(), key=lambda x: x[1], reverse=reverse
            )

        return rankings

    @staticmethod
    def _build_failure_report(
        metrics: Dict[str, Dict[str, MetricsResult]],
    ) -> FailureReport:
        report = FailureReport()

        for tc_id, tc_data in metrics.items():
            for mid, m in tc_data.items():
                if not _is_failure(m):
                    continue
                ft = _classify(m)
                report.add_failure(
                    failure_type=ft.value,
                    model_id=mid,
                    example=tc_id,
                )

        # Edge cases: test cases where every model failed
        case_failure_counts: Dict[str, int] = {}
        model_count = 0
        for tc_id, tc_data in metrics.items():
            model_count = len(tc_data)
            fail_count = sum(1 for m in tc_data.values() if _is_failure(m))
            case_failure_counts[tc_id] = fail_count

        if model_count > 0:
            report.edge_cases = [
                tc_id for tc_id, cnt in case_failure_counts.items()
                if cnt == model_count
            ]

        return report

    @staticmethod
    def _build_model_ranking(
        metric_rankings: Dict[str, List[Tuple[str, float]]],
        avg_quality: Dict[str, float],
        avg_cost: Dict[str, float],
        avg_latency: Dict[str, float],
    ) -> ModelRanking:
        def top(metric: str) -> Optional[str]:
            ranked = metric_rankings.get(metric, [])
            return ranked[0][0] if ranked else None

        # best_cost_efficiency: highest quality / cost ratio
        best_eff: Optional[str] = None
        best_ratio = -1.0
        for mid in avg_quality:
            cost = avg_cost.get(mid, 0.0)
            ratio = avg_quality[mid] / cost if cost > 0 else float("inf")
            if ratio > best_ratio:
                best_ratio = ratio
                best_eff = mid

        return ModelRanking(
            metric_rankings=metric_rankings,
            best_accuracy=top("semantic_similarity"),
            best_cost_efficiency=best_eff,
            best_speed=top("latency_ms"),  # latency ranked lower-is-better
        )

    @staticmethod
    def _generate_recommendations(
        model_ranking: ModelRanking,
        pareto: ParetoParetoFrontier,
        avg_quality: Dict[str, float],
        avg_cost: Dict[str, float],
        avg_latency: Dict[str, float],
    ) -> Dict[str, str]:
        recs: Dict[str, str] = {}

        if model_ranking.best_accuracy:
            recs["highest_accuracy"] = (
                f"Use {model_ranking.best_accuracy} for tasks where output quality matters most."
            )
        if model_ranking.best_cost_efficiency:
            recs["cost_efficiency"] = (
                f"Use {model_ranking.best_cost_efficiency} for low-cost evaluation at acceptable quality."
            )
        if model_ranking.best_speed:
            recs["lowest_latency"] = (
                f"Use {model_ranking.best_speed} for latency-sensitive or real-time applications."
            )
        if pareto.optimal_models:
            frontier_str = ", ".join(pareto.optimal_models)
            recs["pareto_optimal"] = (
                f"Pareto-optimal models for quality/cost trade-off: {frontier_str}."
            )
        if pareto.dominated_models:
            dominated_str = ", ".join(pareto.dominated_models)
            recs["dominated"] = (
                f"Consider replacing {dominated_str} — dominated by other models on both quality and cost."
            )

        return recs
