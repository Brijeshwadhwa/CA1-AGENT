import os
import sys
import pytest
from datetime import date, timedelta

# Ensure parent directory is in path for imports
sys.path.append(os.path.abspath(".."))

from study_planner_agent.memory import StudyMemory
from study_planner_agent.models import Task, StudyPreferences
from study_planner_agent.tools import add_task, build_schedule
from study_planner_agent.config import REFERENCE_DATE, GROQ_API_KEY


# ---------------------------------------------------------
# Deterministic Unit Tests (No LLM API Key Required)
# ---------------------------------------------------------

def test_1_add_single_task():
    mem = StudyMemory()
    res = add_task("Python Assignment", "2026-08-27", mem)
    assert res["success"] is True
    assert len(mem.get_tasks()) == 1
    assert mem.get_tasks()[0].name == "Python Assignment"


def test_2_add_multiple_tasks():
    mem = StudyMemory()
    add_task("Python Assignment", "2026-08-27", mem)
    add_task("SQL Exam", "2026-08-29", mem)
    assert len(mem.get_tasks()) == 2


def test_3_build_schedule():
    mem = StudyMemory()
    add_task("Python Assignment", "2026-08-27", mem)
    res = build_schedule(mem)
    assert res["success"] is True
    assert "schedule" in res
    assert len(res["schedule"]) == 1
    assert res["schedule"][0]["task_name"] == "Python Assignment"


def test_4_invalid_task_name():
    mem = StudyMemory()
    res = add_task("", "2026-08-27", mem)
    assert res["success"] is False
    assert "Invalid task name" in res["error"]


def test_5_invalid_deadline_format():
    mem = StudyMemory()
    res = add_task("Python Assignment", "tomorrow-someday", mem)
    assert res["success"] is False
    assert "Invalid date format" in res["error"]


def test_6_past_deadline():
    mem = StudyMemory()
    past_date = (REFERENCE_DATE - timedelta(days=1)).isoformat()
    res = add_task("Python Assignment", past_date, mem)
    assert res["success"] is False
    assert "already passed" in res["error"]


def test_7_overloaded_schedule():
    mem = StudyMemory()
    mem.save_preference("study_hours_per_day", 1.0)
    due_tomorrow = (REFERENCE_DATE + timedelta(days=1)).isoformat()
    t = Task(name="Massive Project", due=due_tomorrow, estimated_hours=10.0)
    mem.tasks.append(t)

    res = build_schedule(mem)
    assert res["success"] is True
    assert res["overloaded"] is True
    assert "overloaded" in res["error"].lower()


def test_8_memory_persistence():
    mem = StudyMemory()
    mem.add_task("Physics Quiz", "2026-08-28")
    mem.save_preference("study_hours_per_day", 4.0)

    # Inspect context output
    ctx = mem.get_context()
    assert "Physics Quiz" in ctx
    assert "4.0" in ctx


def test_9_preference_persistence():
    mem = StudyMemory()
    mem.save_preference("preferred_time", "morning")
    assert mem.get_preferences().preferred_time == "morning"


# ---------------------------------------------------------
# Live Groq API Smoke Test (Runs when GROQ_API_KEY is set)
# ---------------------------------------------------------

@pytest.mark.skipif(not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here", reason="Groq API key not set")
def test_10_groq_agent_live_smoke():
    from study_planner_agent.agent import StudyPlannerAgent
    agent = StudyPlannerAgent()
    goal = "I have a Python assignment due in three days (2026-08-27) and a SQL exam due in five days (2026-08-29). I can study 3 hours per day."
    result = agent.run_goal(goal)

    assert result["final_answer"] is not None
    assert len(result["trace"]) >= 2
    tool_calls = [t["agent_decision"] for t in result["trace"]]
    assert "add_task" in tool_calls
    assert "build_schedule" in tool_calls
