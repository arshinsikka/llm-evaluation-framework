"""Data models for test cases in LLM evaluation framework."""

from dataclasses import dataclass, field
from typing import Optional, List
from datetime import datetime


@dataclass
class TestCase:
    """Represents a single test case for LLM evaluation.
    
    Attributes:
        id: Unique identifier for the test case
        input: The prompt/query to test
        expected_output: Ground truth/expected answer
        difficulty: Level of difficulty (easy/medium/hard)
        context: Optional additional context
        tags: Optional tags for filtering/organization
        source: Where the test came from (generated/manual)
        created_at: When the test case was created
    """
    
    id: str
    input: str
    expected_output: str
    difficulty: str  # easy, medium, hard
    context: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    source: str = "manual"  # generated or manual
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def __post_init__(self):
        """Validate test case after initialization."""
        if self.difficulty not in ["easy", "medium", "hard"]:
            raise ValueError(f"Difficulty must be easy/medium/hard, got {self.difficulty}")
        
        if self.source not in ["generated", "manual"]:
            raise ValueError(f"Source must be generated or manual, got {self.source}")
        
        if not self.id:
            raise ValueError("Test case ID cannot be empty")
        
        if not self.input:
            raise ValueError("Test case input cannot be empty")
        
        if not self.expected_output:
            raise ValueError("Expected output cannot be empty")