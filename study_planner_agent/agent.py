import os
import sys
import json
import re

# Support flexible imports whether package is imported directly or via parent
try:
    from study_planner_agent.memory import StudyMemory
    from study_planner_agent.models import TraceEntry
    from study_planner_agent.tools import add_task, build_schedule, TOOL_DEFINITIONS
    from study_planner_agent.config import GROQ_API_KEY, MODEL_NAME, MAX_STEPS, REFERENCE_DATE
except ImportError:
    from memory import StudyMemory
    from models import TraceEntry
    from tools import add_task, build_schedule, TOOL_DEFINITIONS
    from config import GROQ_API_KEY, MODEL_NAME, MAX_STEPS, REFERENCE_DATE

from groq import Groq

SYSTEM_PROMPT = """You are an expert AI Study Planner Agent powered by Groq. Your goal is to help students organize study blocks around real academic deadlines.

You operate inside a strict Plan-Act-Observe reasoning loop.

Core Guidelines:
1. Memory Awareness: Inspect the current MEMORY STATE before taking actions. Use stored tasks and student preferences.
2. Tool Usage:
   - Use `add_task(name, due)` to record academic tasks and deadlines.
   - Use `build_schedule()` to generate a prioritized study plan.
   - Never fake or invent tool results. Only state that a task was added if `add_task` succeeded.
3. Iterative Decision Making:
   - Make tool calls as needed, observe the results, then decide your next step.
   - Call `build_schedule()` whenever tasks are added or updated.
4. Error Handling:
   - If a tool returns an error (e.g., past deadline, empty task name, overloaded schedule), handle it gracefully and explain the issue to the user.
5. Student Preferences:
   - Pay attention to user preferences such as available study hours per day and preferred time of day.

Finish your execution by providing a clear, friendly, and well-structured final summary of the plan or status to the user."""


class StudyPlannerAgent:
    """
    T24 Study Planner Agent powered by the Groq SDK.
    Executes a real Plan-Act-Observe loop using Groq tool calling and persistent memory.
    """
    def __init__(
        self,
        memory: StudyMemory = None,
        model_name: str = MODEL_NAME,
        api_key: str = GROQ_API_KEY,
        max_steps: int = MAX_STEPS
    ):
        self.memory = memory if memory is not None else StudyMemory()
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.max_steps = max_steps
        self.trace = []

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set. "
                "Please configure GROQ_API_KEY in your .env file or environment."
            )

        self.client = Groq(api_key=self.api_key, timeout=60.0)

    def run_goal(self, user_goal: str) -> dict:
        """
        Executes the Plan-Act-Observe loop for a user goal using the real Groq API.

        :param user_goal: Student request / prompt.
        :return: Dict containing user_goal, final_answer, trace steps, and memory state.
        """
        self.trace = []
        
        # Parse student preferences directly from prompt if provided
        self._extract_preferences_from_prompt(user_goal)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{self.memory.get_context()}\n\nUSER REQUEST: {user_goal}"}
        ]

        step = 0
        final_answer = ""

        while step < self.max_steps:
            step += 1

            response = None
            for attempt in range(3):
                try:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        tools=TOOL_DEFINITIONS,
                        tool_choice="auto"
                    )
                    break
                except Exception as e:
                    if attempt == 2:
                        raise e
                    import time
                    time.sleep(2)

            choice = response.choices[0]
            message = choice.message

            # Check if Groq LLM decided to call tools
            if message.tool_calls:
                # Format assistant message with tool calls for context
                tool_calls_dict = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    } for tc in message.tool_calls
                ]

                messages.append({
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": tool_calls_dict
                })

                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    try:
                        fn_args = json.loads(tool_call.function.arguments)
                    except Exception:
                        fn_args = {}

                    # ACT: Execute real Python tool
                    tool_res = self._execute_tool(fn_name, fn_args)

                    # OBSERVE: Record step in trace
                    trace_entry = TraceEntry(
                        step=step,
                        agent_decision=fn_name,
                        arguments=fn_args,
                        tool_result=tool_res
                    )
                    self.trace.append(trace_entry)

                    # Append tool result back to Groq message history
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_res)
                    })
            else:
                # Agent decided no further tool calls are needed -> final answer
                final_answer = message.content or "Completed request."
                break

        # Record turn interaction into persistent memory
        self.memory.record_interaction(user_goal, final_answer)

        return {
            "user_goal": user_goal,
            "final_answer": final_answer,
            "trace": [t.to_dict() for t in self.trace],
            "memory": self.memory
        }

    def _extract_preferences_from_prompt(self, prompt: str) -> None:
        """Helper to extract study preferences from user prompt into memory."""
        lower_p = prompt.lower()

        match_hours = re.search(r'(\d+(?:\.\d+)?)\s*hours?\s*(?:per\s*day|a\s*day|daily|on\s*weekdays)', lower_p)
        if match_hours:
            hours = float(match_hours.group(1))
            self.memory.save_preference("study_hours_per_day", hours)

        for slot in ["morning", "afternoon", "evening", "night"]:
            if slot in lower_p:
                self.memory.save_preference("preferred_time", slot)

    def _execute_tool(self, tool_name: str, args: dict) -> dict:
        """Dispatches tool calls to local Python implementations."""
        if tool_name == "add_task":
            name = args.get("name", "")
            due = args.get("due", "")
            return add_task(name=name, due=due, memory=self.memory)
        elif tool_name == "build_schedule":
            return build_schedule(memory=self.memory)
        else:
            return {"success": False, "error": f"Unknown tool: {tool_name}"}
