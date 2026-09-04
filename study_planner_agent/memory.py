from typing import List, Dict, Any, Optional
from study_planner_agent.models import Task, StudyPreferences

class StudyMemory:
    """
    Dedicated in-session persistent memory component for the Study Planner Agent.
    
    Stores tasks, deadlines, task statuses, user study preferences,
    and formats them as structured context for the agent plan-act loop.
    """
    def __init__(self):
        self.tasks: List[Task] = []
        self.preferences: StudyPreferences = StudyPreferences()
        self.history: List[Dict[str, str]] = []

    def add_task(self, name: str, due: str, estimated_hours: float = 3.0) -> Task:
        """Add a new task or update an existing task with the same name."""
        for t in self.tasks:
            if t.name.lower() == name.lower():
                t.due = due
                t.estimated_hours = estimated_hours
                t.status = "pending"
                return t
        
        new_task = Task(name=name, due=due, estimated_hours=estimated_hours)
        self.tasks.append(new_task)
        return new_task

    def get_tasks(self, status: Optional[str] = None) -> List[Task]:
        """Retrieve tasks, optionally filtered by status."""
        if status:
            return [t for t in self.tasks if t.status.lower() == status.lower()]
        return self.tasks

    def mark_completed(self, name: str) -> bool:
        """Mark a task as completed."""
        for t in self.tasks:
            if t.name.lower() == name.lower():
                t.status = "completed"
                return True
        return False

    def save_preference(self, key: str, value: Any) -> None:
        """Save or update user study preferences."""
        if hasattr(self.preferences, key):
            # Attempt type conversion if field exists
            curr_val = getattr(self.preferences, key)
            if isinstance(curr_val, float):
                setattr(self.preferences, key, float(value))
            elif isinstance(curr_val, int):
                setattr(self.preferences, key, int(value))
            else:
                setattr(self.preferences, key, str(value))
        else:
            setattr(self.preferences, key, value)

    def get_preferences(self) -> StudyPreferences:
        """Retrieve user preferences."""
        return self.preferences

    def record_interaction(self, user_msg: str, agent_response: str) -> None:
        """Record turn history into memory."""
        self.history.append({"user": user_msg, "agent": agent_response})

    def get_context(self) -> str:
        """
        Retrieves current memory state formatted as context for the LLM prompt.
        Ensures the agent is aware of all currently stored tasks, deadlines, and preferences.
        """
        pref_str = (
            f"Study Hours Available Per Day: {self.preferences.study_hours_per_day}\n"
            f"Preferred Time of Day: {self.preferences.preferred_time}"
        )
        
        if not self.tasks:
            task_str = "No stored tasks currently."
        else:
            task_lines = []
            for i, t in enumerate(self.tasks, 1):
                task_lines.append(f"{i}. Task: '{t.name}' | Due: {t.due} | Status: {t.status} | Est. Hours: {t.estimated_hours}h")
            task_str = "\n".join(task_lines)

        return (
            "=== MEMORY STATE ===\n"
            "USER PREFERENCES:\n"
            f"{pref_str}\n\n"
            "STORED TASKS & DEADLINES:\n"
            f"{task_str}\n"
            "===================="
        )

    def clear(self) -> None:
        """Reset memory state."""
        self.tasks.clear()
        self.preferences = StudyPreferences()
        self.history.clear()
