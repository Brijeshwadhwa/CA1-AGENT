# T24 Study Planner Agent (Groq LLM Powered)

The Study Planner Agent relies on two core tools: `add_task(name, due)`, which validates task names and deadlines in YYYY-MM-DD format and adds them to memory, and `build_schedule()`, which evaluates deadline urgency, daily study hours, and time preferences to build an organized study schedule. The agent dynamically decides when to invoke these tools within its Plan–Act–Observe loop.

The agent features persistent state management through `StudyMemory`, which stores active tasks, deadlines, completion statuses, and student preferences across multiple turns. Before each action, the agent context includes this memory state so it can seamlessly recall previous user requests and update schedules without losing context.

An honest failure occurred when the agent received a task with a deadline that had already passed relative to the reference date. The `add_task` tool caught the past date during validation and returned a structured error response (`success: False`), which the agent observed and gracefully reported back to the user with makeup options rather than crashing.

**Contributions:** Entire project (agent loop, tools, persistent memory, test suite, and notebook demo) designed and implemented by Brijesh Wadhwa.
