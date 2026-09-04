from datetime import date, datetime, timedelta
from typing import Dict, Any, List
from study_planner_agent.models import ToolResult, Task
from study_planner_agent.memory import StudyMemory
from study_planner_agent.config import REFERENCE_DATE

def add_task(name: str, due: str, memory: StudyMemory) -> Dict[str, Any]:
    """
    Validates and adds an academic task to the agent's persistent memory.

    :param name: Task title/name.
    :param due: Due date string in YYYY-MM-DD format.
    :param memory: Persistent StudyMemory instance.
    :return: Structured result dictionary.
    """
    # 1. Validate task name
    if not name or not isinstance(name, str) or not name.strip():
        res = ToolResult(
            success=False,
            error="Invalid task name. Name cannot be empty or blank."
        )
        return res.to_dict()

    clean_name = name.strip()

    # 2. Validate deadline format
    clean_due = due.strip() if isinstance(due, str) else ""
    parsed_date = None
    
    # Support YYYY-MM-DD date parsing
    try:
        parsed_date = datetime.strptime(clean_due, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        res = ToolResult(
            success=False,
            error=f"Invalid date format '{due}'. Deadline must be in YYYY-MM-DD format."
        )
        return res.to_dict()

    # 3. Check for past deadline relative to reference date
    if parsed_date < REFERENCE_DATE:
        res = ToolResult(
            success=False,
            error=f"The deadline ({clean_due}) has already passed relative to today ({REFERENCE_DATE})."
        )
        return res.to_dict()

    # 4. Add task to persistent memory
    task = memory.add_task(name=clean_name, due=clean_due)

    res = ToolResult(
        success=True,
        message="Task added successfully.",
        data={"task": task.to_dict()}
    )
    return res.to_dict()


def build_schedule(memory: StudyMemory) -> Dict[str, Any]:
    """
    Reads all stored tasks and preferences from memory, prioritizes urgent deadlines,
    and allocates study blocks before deadlines.

    :param memory: Persistent StudyMemory instance.
    :return: Structured schedule dictionary.
    """
    tasks = memory.get_tasks()
    preferences = memory.get_preferences()

    if not tasks:
        res = ToolResult(
            success=True,
            message="No stored tasks found. Please add tasks before building a schedule.",
            data={"schedule": [], "overloaded": False}
        )
        return res.to_dict()

    pending_tasks = [t for t in tasks if t.status.lower() == "pending"]

    if not pending_tasks:
        res = ToolResult(
            success=True,
            message="All stored tasks are marked as completed! No active study schedule needed.",
            data={"schedule": [], "overloaded": False}
        )
        return res.to_dict()

    # Parse dates & calculate days remaining relative to REFERENCE_DATE
    task_schedules = []
    overloaded = False
    warning_msg = ""

    # Sort tasks by deadline (earliest first)
    def get_due_date(task: Task) -> date:
        try:
            return datetime.strptime(task.due, "%Y-%m-%d").date()
        except ValueError:
            return date.max

    sorted_tasks = sorted(pending_tasks, key=get_due_date)

    daily_hours = preferences.study_hours_per_day
    preferred_time = preferences.preferred_time

    current_sim_date = REFERENCE_DATE
    schedule_blocks = []

    for task in sorted_tasks:
        due_date = get_due_date(task)
        days_available = (due_date - current_sim_date).days

        # Capacity check: total study hours needed vs total capacity before due date
        # Assuming task requires estimated_hours
        hours_needed = task.estimated_hours
        capacity = max(1, days_available) * daily_hours

        if hours_needed > capacity or days_available < 0:
            overloaded = True
            warning_msg = f"The schedule is overloaded. Task '{task.name}' requires {hours_needed} hours but only {days_available} days ({capacity}h available) remain before its deadline ({task.due})."

        # Generate block allocations per day
        allocated_hours = 0.0
        day_offset = 0
        blocks = []

        while allocated_hours < hours_needed and day_offset <= max(0, days_available):
            block_date = current_sim_date + timedelta(days=day_offset)
            if block_date > due_date:
                break
            
            block_hours = min(daily_hours, hours_needed - allocated_hours)
            blocks.append({
                "date": block_date.isoformat(),
                "time_slot": preferred_time,
                "duration_hours": round(block_hours, 1),
                "activity": f"Study for '{task.name}'"
            })
            allocated_hours += block_hours
            day_offset += 1

        schedule_blocks.append({
            "task_name": task.name,
            "due_date": task.due,
            "priority": "HIGH" if days_available <= 3 else "MEDIUM",
            "estimated_hours": hours_needed,
            "days_remaining": max(0, days_available),
            "study_blocks": blocks
        })

    data: Dict[str, Any] = {
        "schedule": schedule_blocks,
        "overloaded": overloaded,
        "study_hours_per_day": daily_hours,
        "preferred_time": preferred_time
    }

    if overloaded:
        res = ToolResult(
            success=True,
            message="Schedule built with overload warnings.",
            error=warning_msg,
            data=data
        )
    else:
        res = ToolResult(
            success=True,
            message="Schedule built successfully.",
            data=data
        )

    return res.to_dict()


# OpenAPI / OpenAI JSON Function Schemas for LLM Tool Calling
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Add a new academic task with a deadline (YYYY-MM-DD) to persistent agent memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The name or title of the academic assignment or exam."
                    },
                    "due": {
                        "type": "string",
                        "description": "The deadline date in YYYY-MM-DD format."
                    }
                },
                "required": ["name", "due"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "build_schedule",
            "description": "Inspects stored tasks & preferences from memory, prioritizes urgent deadlines, and builds a study schedule.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]
