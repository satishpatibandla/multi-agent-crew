"""
CrewAI Engine - Dynamically creates and runs crews from UI input.
Supports real-time observability, agentic patterns, temperature, memory, and abort.
"""
import os
import sys
import time
import queue
import logging
import traceback
import threading
from typing import Optional
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

load_dotenv()

# --- Logging Setup ---
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

file_handler = logging.FileHandler("crew_debug.log", mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))

logging.basicConfig(level=logging.DEBUG, handlers=[file_handler, console_handler])
logger = logging.getLogger("crew_engine")


class CrewAbortedError(Exception):
    """Raised when a crew run is aborted by the user."""
    pass


def get_llm(model: str = "mistral", temperature: float = 0.7):
    """Create a ChatOpenAI instance pointing to local Ollama."""
    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("OPENAI_API_KEY", "NA")

    logger.info(f"[LLM] Creating LLM: model={model}, temp={temperature}, base_url={base_url}")
    try:
        llm = ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
        )
        logger.info("[LLM] ✅ LLM client created")
        return llm
    except Exception as e:
        logger.error(f"[LLM] ❌ Failed: {e}")
        logger.debug(traceback.format_exc())
        raise


def get_composio_tools():
    """Fetch Composio search tools (filtered to tavily only)."""
    ALLOWED_TOOLS = {"composio_search_tavily"}

    logger.info("[COMPOSIO] Loading search tools...")

    composio_key = os.getenv("COMPOSIO_API_KEY", "")
    if not composio_key or composio_key == "your_key_here":
        logger.warning("[COMPOSIO] ⚠️ COMPOSIO_API_KEY not set.")
        return []

    try:
        from composio import Composio
        from composio_crewai import CrewAIProvider

        composio = Composio(provider=CrewAIProvider())
        all_tools = composio.tools.get(user_id="default", toolkits=["COMPOSIO_SEARCH"])

        filtered = [t for t in all_tools if getattr(t, "name", "").lower() in ALLOWED_TOOLS]
        for t in filtered:
            logger.info(f"[COMPOSIO]   ✅ {getattr(t, 'name', '?')}")

        logger.info(f"[COMPOSIO] ✅ {len(filtered)} tools (from {len(all_tools)})")
        return filtered
    except ImportError as e:
        logger.error(f"[COMPOSIO] ❌ Import error: {e}")
        return []
    except Exception as e:
        logger.error(f"[COMPOSIO] ❌ Failed: {e}")
        logger.debug(traceback.format_exc())
        return []


def _make_step_callback(log_queue: queue.Queue, abort_event: Optional[threading.Event] = None):
    """Create a step_callback that pushes events to the queue and checks for abort."""
    def on_step(step_output):
        # Check for abort
        if abort_event and abort_event.is_set():
            logger.warning("[ABORT] Crew abort requested!")
            raise CrewAbortedError("Crew run aborted by user")

        try:
            text = str(step_output)
            agent_name = str(getattr(step_output, "agent", "Agent"))

            if hasattr(step_output, "tool"):
                tool_name = getattr(step_output, "tool", "unknown")
                tool_input = str(getattr(step_output, "tool_input", ""))[:200]
                log_queue.put({
                    "type": "step", "agent": agent_name,
                    "action": "tool_call",
                    "detail": f"Calling: {tool_name}",
                    "extra": tool_input, "ts": time.time(),
                })
            elif hasattr(step_output, "thought"):
                thought = str(getattr(step_output, "thought", ""))[:300]
                log_queue.put({
                    "type": "step", "agent": agent_name,
                    "action": "thinking", "detail": thought, "ts": time.time(),
                })
            elif hasattr(step_output, "result"):
                result = str(getattr(step_output, "result", ""))[:300]
                log_queue.put({
                    "type": "step", "agent": agent_name,
                    "action": "observation", "detail": result, "ts": time.time(),
                })
            else:
                log_queue.put({
                    "type": "step", "agent": agent_name,
                    "action": "step", "detail": text[:300], "ts": time.time(),
                })

            logger.debug(f"[STEP_CB] {agent_name}: {text[:100]}")
        except Exception as e:
            logger.warning(f"[STEP_CB] Error: {e}")
    return on_step


def _make_task_callback(log_queue: queue.Queue):
    """Create a task_callback that pushes task completion events."""
    def on_task(task_output):
        try:
            agent_name = str(getattr(task_output, "agent", "Agent"))
            description = str(getattr(task_output, "description", ""))[:100]
            output = str(task_output)[:200]
            log_queue.put({
                "type": "task_done", "agent": agent_name,
                "detail": f"Completed: {description}",
                "output_preview": output, "ts": time.time(),
            })
            logger.info(f"[TASK_CB] ✅ {agent_name}: {description[:60]}")
        except Exception as e:
            logger.warning(f"[TASK_CB] Error: {e}")
    return on_task


def run_crew(
    agents_config: list[dict],
    tasks_config: list[dict],
    model: str = "mistral",
    enable_search: bool = False,
    process: str = "sequential",
    temperature: float = 0.7,
    memory: bool = False,
    log_queue: Optional[queue.Queue] = None,
    abort_event: Optional[threading.Event] = None,
) -> dict:
    """
    Run a CrewAI crew from config dicts.
    Supports sequential and hierarchical (supervisor) process patterns.
    """
    start_time = time.time()
    process_type = Process.hierarchical if process == "hierarchical" else Process.sequential

    if log_queue:
        log_queue.put({"type": "status", "detail": "Initializing crew...", "ts": time.time()})

    logger.info("=" * 60)
    logger.info("[CREW] 🚀 Starting crew execution")
    logger.info(f"[CREW] Model: {model} | Temp: {temperature} | Process: {process} | Memory: {memory}")
    logger.info(f"[CREW] Agents: {len(agents_config)} | Tasks: {len(tasks_config)} | Search: {enable_search}")
    logger.info("=" * 60)

    # Step 1: LLM
    if log_queue:
        log_queue.put({"type": "status", "detail": f"Creating LLM ({model}, temp={temperature})...", "ts": time.time()})
    llm = get_llm(model, temperature)

    # Step 2: Tools
    search_tools = []
    if enable_search:
        if log_queue:
            log_queue.put({"type": "status", "detail": "Loading search tools...", "ts": time.time()})
        search_tools = get_composio_tools()
        if log_queue:
            log_queue.put({"type": "status", "detail": f"Loaded {len(search_tools)} search tool(s)", "ts": time.time()})

    # Step 3: Agents
    if log_queue:
        log_queue.put({"type": "status", "detail": "Creating agents...", "ts": time.time()})

    agents = []
    for i, ac in enumerate(agents_config):
        agent_has_search = ac.get("enable_search", False) and len(search_tools) > 0
        agent_tools = search_tools if agent_has_search else []

        logger.info(f"  Agent {i+1}: role='{ac['role']}', search={agent_has_search}")

        agent = Agent(
            role=ac["role"],
            goal=ac["goal"],
            backstory=ac.get("backstory", "You are a helpful AI assistant."),
            verbose=True,
            allow_delegation=(process == "hierarchical"),
            llm=llm,
            tools=agent_tools,
        )
        agents.append(agent)

        if log_queue:
            log_queue.put({
                "type": "status",
                "detail": f"Agent {i+1} ready: {ac['role']}",
                "ts": time.time(),
            })

    # Step 4: Tasks
    tasks = []
    for i, tc in enumerate(tasks_config):
        agent_idx = min(tc.get("agent_index", 0), len(agents) - 1)
        task = Task(
            description=tc["description"],
            expected_output=tc.get("expected_output", "A detailed response."),
            agent=agents[agent_idx],
        )
        tasks.append(task)

    # Build crew with callbacks
    step_cb = _make_step_callback(log_queue, abort_event) if log_queue else None
    task_cb = _make_task_callback(log_queue) if log_queue else None

    crew_kwargs = dict(
        agents=agents,
        tasks=tasks,
        verbose=True,
        process=process_type,
        memory=memory,
        step_callback=step_cb,
        task_callback=task_cb,
    )

    # Hierarchical mode needs a manager LLM
    if process_type == Process.hierarchical:
        crew_kwargs["manager_llm"] = llm
        if log_queue:
            log_queue.put({"type": "status", "detail": "🧑‍💼 Hierarchical mode: Manager agent will coordinate", "ts": time.time()})
        logger.info("[CREW] Hierarchical mode — manager agent will coordinate tasks")

    if memory and log_queue:
        log_queue.put({"type": "status", "detail": "🧠 Memory enabled — agents will retain context", "ts": time.time()})

    if log_queue:
        log_queue.put({"type": "status", "detail": "🏃 Crew started! Waiting for LLM...", "ts": time.time()})

    logger.info(f"[CREW] 🏃 Kicking off crew (process={process})...")

    crew = Crew(**crew_kwargs)

    try:
        result = crew.kickoff()
        elapsed = time.time() - start_time

        logger.info(f"[CREW] ✅ Done in {elapsed:.1f}s")

        tasks_output = []
        if hasattr(result, "tasks_output"):
            for i, task_out in enumerate(result.tasks_output):
                out_str = str(task_out)
                agent_role = agents_config[tasks_config[i].get("agent_index", 0)]["role"]
                tasks_output.append({
                    "task": tasks_config[i]["description"][:100],
                    "agent": agent_role,
                    "output": out_str,
                })

        final = {
            "result": str(result),
            "tasks_output": tasks_output,
            "elapsed_seconds": round(elapsed, 1),
        }

        if log_queue:
            log_queue.put({"type": "complete", "data": final, "ts": time.time()})

        return final

    except CrewAbortedError:
        elapsed = time.time() - start_time
        logger.warning(f"[CREW] ⛔ Aborted after {elapsed:.1f}s")
        if log_queue:
            log_queue.put({"type": "aborted", "detail": f"Crew aborted after {elapsed:.1f}s", "ts": time.time()})
        return {"result": "Crew run was aborted.", "tasks_output": [], "elapsed_seconds": round(elapsed, 1)}

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"[CREW] ❌ Failed after {elapsed:.1f}s: {e}")
        logger.error(traceback.format_exc())
        if log_queue:
            log_queue.put({"type": "error", "detail": str(e), "ts": time.time()})
        raise
