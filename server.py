"""
FastAPI server for CrewAI Dashboard with SSE observability and abort support.
"""
import os
import sys
import json
import time
import queue
import logging
import traceback
import threading

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from crew_engine import run_crew

load_dotenv()

# --- Logging ---
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

file_handler = logging.FileHandler("server_debug.log", mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))

logging.basicConfig(level=logging.DEBUG, handlers=[file_handler, console_handler])
logger = logging.getLogger("server")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

app = FastAPI(title="CrewAI Dashboard API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Active run tracking for abort
active_abort_event: threading.Event | None = None
active_lock = threading.Lock()


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    logger.info(f"[HTTP] → {request.method} {request.url.path}")
    try:
        response = await call_next(request)
        elapsed = time.time() - start
        logger.info(f"[HTTP] ← {request.url.path} → {response.status_code} ({elapsed:.2f}s)")
        return response
    except Exception as e:
        logger.error(f"[HTTP] ← {request.url.path} → ERROR: {e}")
        raise


# --- Models ---
class AgentConfig(BaseModel):
    role: str
    goal: str
    backstory: str = "You are a helpful AI assistant."
    enable_search: bool = False


class TaskConfig(BaseModel):
    description: str
    expected_output: str = "A detailed response."
    agent_index: int = 0


class CrewRequest(BaseModel):
    agents: list[AgentConfig]
    tasks: list[TaskConfig]
    model: str = "mistral"
    enable_search: bool = False
    process: str = "sequential"
    temperature: float = 0.7
    memory: bool = False


# --- Endpoints ---
@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/models")
async def list_models():
    ollama_url = "http://localhost:11434/api/tags"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(ollama_url, timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            models = [
                {
                    "name": m["name"],
                    "size": round(m.get("size", 0) / (1024**3), 1),
                    "modified": m.get("modified_at", ""),
                }
                for m in data.get("models", [])
            ]
            logger.info(f"[MODELS] ✅ Found {len(models)} models")
            return {"models": models}
    except httpx.ConnectError:
        return {"models": [], "error": "Cannot connect to Ollama."}
    except Exception as e:
        return {"models": [], "error": str(e)}


@app.post("/api/abort")
async def abort_run():
    """Abort the currently running crew."""
    global active_abort_event
    with active_lock:
        if active_abort_event:
            active_abort_event.set()
            logger.warning("[ABORT] ⛔ Abort signal sent to crew")
            return {"status": "aborting"}
        else:
            logger.info("[ABORT] No active run to abort")
            return {"status": "no_active_run"}


@app.post("/api/run")
async def run_crew_endpoint(req: CrewRequest):
    """Run crew with SSE streaming for real-time observability."""
    global active_abort_event

    logger.info("=" * 60)
    logger.info("[RUN] 🚀 Crew run requested (SSE)")
    logger.info(f"[RUN] Model: {req.model} | Temp: {req.temperature} | Process: {req.process} | Memory: {req.memory}")
    logger.info(f"[RUN] Agents: {len(req.agents)} | Tasks: {len(req.tasks)}")
    logger.info("=" * 60)

    log_queue = queue.Queue()
    abort_event = threading.Event()

    with active_lock:
        active_abort_event = abort_event

    agents_config = [a.model_dump() for a in req.agents]
    tasks_config = [t.model_dump() for t in req.tasks]

    def crew_worker():
        try:
            run_crew(
                agents_config=agents_config,
                tasks_config=tasks_config,
                model=req.model,
                enable_search=req.enable_search,
                process=req.process,
                temperature=req.temperature,
                memory=req.memory,
                log_queue=log_queue,
                abort_event=abort_event,
            )
        except Exception as e:
            if not abort_event.is_set():
                log_queue.put({"type": "error", "detail": str(e), "ts": time.time()})
        finally:
            with active_lock:
                global active_abort_event
                active_abort_event = None

    thread = threading.Thread(target=crew_worker, daemon=True)
    thread.start()

    async def event_stream():
        while True:
            try:
                event = log_queue.get(timeout=0.5)
                event_type = event.get("type", "message")
                data = json.dumps(event, default=str)
                yield f"event: {event_type}\ndata: {data}\n\n"

                if event_type in ("complete", "error", "aborted"):
                    break

            except queue.Empty:
                yield f"event: ping\ndata: {{}}\n\n"
                if not thread.is_alive():
                    yield f"event: error\ndata: {{\"type\":\"error\",\"detail\":\"Thread terminated\"}}\n\n"
                    break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("[STARTUP] CrewAI Dashboard API v3 starting...")
    logger.info(f"[STARTUP] COMPOSIO_API_KEY: {'✅' if os.getenv('COMPOSIO_API_KEY') else '❌'}")
    logger.info(f"[STARTUP] OPENAI_BASE_URL: {os.getenv('OPENAI_BASE_URL', 'not set')}")
    logger.info("=" * 60)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
