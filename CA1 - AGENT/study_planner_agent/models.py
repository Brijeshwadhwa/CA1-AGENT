from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional

@dataclass
class Task:
    """Represents an academic task with a name and due date."""
    name: str
    due: str
    status: str = "pending"
    estimated_hours: float = 3.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class StudyPreferences:
    """Represents user study constraints and preferences."""
    study_hours_per_day: float = 3.0
    preferred_time: str = "evening"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class ToolResult:
    """Structured response returned by tools to the LLM agent."""
    success: bool
    message: str = ""
    error: Optional[str] = None
    data: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        res = {"success": self.success}
        if self.message:
            res["message"] = self.message
        if self.error:
            res["error"] = self.error
        if self.data:
            res.update(self.data)
        return res

@dataclass
class TraceEntry:
    """Represents a single step in the agent's plan-act loop trace."""
    step: int
    agent_decision: str
    arguments: Dict[str, Any]
    tool_result: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
