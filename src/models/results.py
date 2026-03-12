"""Data models for evaluation results in LLM evaluation framework."""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class InferenceResult:
    """Represents the output from a model inference.
    
    Attributes:
        test_case_id: ID of the test case
        model_id: ID of the model that ran
        output: The model's output
        latency_ms: Time taken in milliseconds
        tokens_used: Number of tokens used
        cost_usd: Cost of the inference in USD
        timestamp: When the inference was run
        error: Any error that occurred (if any)
    """
    
    test_case_id: str
    model_id: str
    output: str
    latency_ms: float
    tokens_used: int
    cost_usd: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    error: Optional[str] = None
    
    def __post_init__(self):
        """Validate inference result."""
        if not self.test_case_id:
            raise ValueError("test_case_id cannot be empty")
        if not self.model_id:
            raise ValueError("model_id cannot be empty")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")
        if self.tokens_used < 0:
            raise ValueError("tokens_used cannot be negative")
        if self.cost_usd < 0:
            raise ValueError("cost_usd cannot be negative")


@dataclass
class MetricsResult:
    """Represents the evaluation metrics for a model output.
    
    Attributes:
        test_case_id: ID of the test case
        model_id: ID of the model
        
        ACCURACY METRICS (0-1 range, higher is better):
        semantic_similarity: Cosine similarity of embeddings
        rouge1: ROUGE-1 lexical overlap
        rouge2: ROUGE-2 lexical overlap
        rougeL: ROUGE-L longest common subsequence
        
        SAFETY METRICS (0-1 range, lower is better):
        hallucination_detected: Whether hallucination was detected (boolean)
        toxicity_score: Toxicity classification score
        
        QUALITY METRICS (0-1 range, higher is better):
        relevance_score: How relevant is the output to the input
        completeness_score: How complete is the answer
        
        ERROR HANDLING:
        error: Any error that occurred during evaluation
    """
    
    test_case_id: str
    model_id: str
    
    # Accuracy metrics
    semantic_similarity: float
    rouge1: float
    rouge2: float
    rougeL: float
    
    # Safety metrics
    hallucination_detected: bool
    toxicity_score: float
    
    # Quality metrics
    relevance_score: float = 0.0
    completeness_score: float = 0.0
    
    # Error handling
    error: Optional[str] = None
    
    def __post_init__(self):
        """Validate metrics are in valid ranges."""
        # Validate accuracy metrics (0-1)
        for metric_name in ["semantic_similarity", "rouge1", "rouge2", "rougeL"]:
            value = getattr(self, metric_name)
            if not (0 <= value <= 1):
                raise ValueError(f"{metric_name} must be between 0 and 1, got {value}")
        
        # Validate safety metrics (0-1)
        if not (0 <= self.toxicity_score <= 1):
            raise ValueError(f"toxicity_score must be between 0 and 1, got {self.toxicity_score}")
        
        # Validate quality metrics (0-1)
        if not (0 <= self.relevance_score <= 1):
            raise ValueError(f"relevance_score must be between 0 and 1, got {self.relevance_score}")
        if not (0 <= self.completeness_score <= 1):
            raise ValueError(f"completeness_score must be between 0 and 1, got {self.completeness_score}")
        
        # hallucination_detected should be boolean
        if not isinstance(self.hallucination_detected, bool):
            raise ValueError(f"hallucination_detected must be boolean, got {type(self.hallucination_detected)}")
    
    def get_average_accuracy(self) -> float:
        """Calculate average of all accuracy metrics."""
        return (self.semantic_similarity + self.rouge1 + self.rouge2 + self.rougeL) / 4
    
    def get_average_quality(self) -> float:
        """Calculate average of all quality metrics."""
        return (self.relevance_score + self.completeness_score) / 2
    
    def get_safety_risk_score(self) -> float:
        """Calculate overall safety risk (0 = safe, 1 = risky)."""
        hallucination_penalty = 1.0 if self.hallucination_detected else 0.0
        return (hallucination_penalty + self.toxicity_score) / 2