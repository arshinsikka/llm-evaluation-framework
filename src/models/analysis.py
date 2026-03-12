"""Data models for analysis results in LLM evaluation framework."""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from enum import Enum


class FailureType(Enum):
    """Categories of failure modes."""
    HALLUCINATION = "hallucination"  # Model made up facts
    MISUNDERSTANDING = "misunderstanding"  # Didn't grasp the task
    MISSING_INFO = "missing_info"  # Incomplete answer
    OFF_TOPIC = "off_topic"  # Irrelevant content
    QUALITY_ISSUES = "quality_issues"  # Verbose, vague, incoherent
    OTHER = "other"  # Doesn't fit above


@dataclass
class FailureReport:
    """Report on failure patterns across all evaluations.
    
    Attributes:
        failure_counts: Count of each failure type
        failure_examples: Examples of failures for each type
        model_failure_matrix: Which models fail on which types
        edge_cases: Edge cases where all models struggle
    """
    
    failure_counts: Dict[str, int] = field(default_factory=dict)
    failure_examples: Dict[str, List[str]] = field(default_factory=dict)
    model_failure_matrix: Dict[str, Dict[str, int]] = field(default_factory=dict)
    edge_cases: List[str] = field(default_factory=list)
    total_failures: int = 0
    
    def add_failure(self, failure_type: str, model_id: str, example: str = None):
        """Add a failure instance."""
        self.failure_counts[failure_type] = self.failure_counts.get(failure_type, 0) + 1
        
        if example:
            if failure_type not in self.failure_examples:
                self.failure_examples[failure_type] = []
            self.failure_examples[failure_type].append(example)
        
        if model_id not in self.model_failure_matrix:
            self.model_failure_matrix[model_id] = {}
        self.model_failure_matrix[model_id][failure_type] = \
            self.model_failure_matrix[model_id].get(failure_type, 0) + 1
        
        self.total_failures += 1


@dataclass
class ParetoParetoFrontier:
    """Represents the Pareto frontier for model comparison.
    
    Models on the frontier are Pareto-optimal: you can't improve
    one metric without hurting another.
    """
    
    optimal_models: List[str] = field(default_factory=list)
    quality_cost_tradeoff: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    quality_latency_tradeoff: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    dominated_models: List[str] = field(default_factory=list)


@dataclass
class ModelRanking:
    """Rankings of models by each metric."""
    
    metric_rankings: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)
    # format: {metric_name: [(model_id, score), ...]}
    
    overall_winner: Optional[str] = None
    best_accuracy: Optional[str] = None
    best_cost_efficiency: Optional[str] = None
    best_speed: Optional[str] = None
    most_reliable: Optional[str] = None


@dataclass
class StatisticalTest:
    """Result of statistical significance test between two models."""
    
    model_1: str
    model_2: str
    metric: str
    t_statistic: float
    p_value: float
    mean_diff: float
    confidence_interval: Tuple[float, float]
    is_significant: bool = False
    
    def __post_init__(self):
        """Determine significance at 0.05 level."""
        self.is_significant = self.p_value < 0.05


@dataclass
class DifficultyAnalysis:
    """Analysis of model performance across difficulty levels."""
    
    easy_accuracy: Dict[str, float] = field(default_factory=dict)  # {model: accuracy}
    medium_accuracy: Dict[str, float] = field(default_factory=dict)
    hard_accuracy: Dict[str, float] = field(default_factory=dict)
    
    consistency_score: Dict[str, float] = field(default_factory=dict)
    # How well does a model maintain performance across difficulties?
    
    def get_difficulty_drop(self, model_id: str) -> float:
        """Calculate drop in accuracy from easy to hard."""
        if model_id not in self.easy_accuracy or model_id not in self.hard_accuracy:
            return 0.0
        return self.easy_accuracy[model_id] - self.hard_accuracy[model_id]


@dataclass
class AnalysisReport:
    """Complete analysis report of evaluation results.
    
    This is the main output of the comparative analyzer,
    containing all findings, rankings, trade-offs, and recommendations.
    """
    
    evaluation_name: str
    total_test_cases: int
    models_evaluated: List[str] = field(default_factory=list)
    
    # Rankings and comparisons
    metric_rankings: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)
    model_ranking: Optional[ModelRanking] = None
    
    # Trade-off analysis
    pareto_frontier: Optional[ParetoParetoFrontier] = None
    quality_cost_analysis: Dict[str, float] = field(default_factory=dict)
    quality_latency_analysis: Dict[str, float] = field(default_factory=dict)
    
    # Failure analysis
    failure_analysis: Optional[FailureReport] = None
    
    # Statistical analysis
    statistical_tests: List[StatisticalTest] = field(default_factory=list)
    
    # Difficulty analysis
    difficulty_analysis: Optional[DifficultyAnalysis] = None
    
    # Recommendations
    recommendations: Dict[str, str] = field(default_factory=dict)
    # format: {use_case: recommended_model}
    
    # Summary metrics
    average_accuracy: Dict[str, float] = field(default_factory=dict)
    average_cost: Dict[str, float] = field(default_factory=dict)
    average_latency: Dict[str, float] = field(default_factory=dict)
    
    def add_recommendation(self, use_case: str, model_id: str, reasoning: str = None):
        """Add a recommendation."""
        self.recommendations[use_case] = model_id
    
    def get_winner_by_criteria(self, criteria: str) -> Optional[str]:
        """Get the best model for a specific criteria."""
        if not self.metric_rankings or criteria not in self.metric_rankings:
            return None
        
        # Rankings are sorted highest to lowest
        if self.metric_rankings[criteria]:
            return self.metric_rankings[criteria][0][0]  # First is best
        return None