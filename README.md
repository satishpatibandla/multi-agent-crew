# multi-agent-crew

A comprehensive guide to the **CrewAI Multi-Agent Dashboard**, including the theoretical architecture of CrewAI, how agents work, and how to use this application.

![CrewAI Dashboard](./docs/dashboard.png)

---

## 🏗️ Architecture Overview

This application manages a **Multi-Agent System (MAS)** where autonomous AI agents collaborate to solve complex tasks.

### High-Level Components

1.  **Frontend (Next.js + React)**
    *   **Dashboard UI**: Users configure agents, tasks, and settings (Model, Temperature, Process).
    *   **Observability**: Consumes Server-Sent Events (SSE) to display real-time agent thoughts/actions.
    *   **Report Generation**: Compiles run data into Markdown reports.

2.  **Backend (FastAPI)**
    *   **API Layer**: Exposes endpoints for running crews (`/api/run`) and aborting (`/api/abort`).
    *   **Orchestration**: Runs CrewAI processes in background threads to prevent blocking.
    *   **Streaming**: Pushes live events (thoughts, tool calls) to the frontend via SSE.

3.  **CrewAI Engine (Python)**
    *   **Agents**: Autonomous units with roles, goals, and LLMs.
    *   **Tasks**: Specific units of work assigned to agents.
    *   **Process**: The workflow strategy (Sequential vs Hierarchical).
    *   **Memory**: Context retention system (Short-term, Long-term, Entity).

---

## 🧠 CrewAI Theory of Operation

### 1. Agents
An **Agent** is an autonomous entity that emulates a specific role.
*   **Role**: What it is (e.g., "Senior Researcher").
*   **Goal**: What it aims to achieve.
*   **Backstory**: Context that shapes its behavior and tone.
*   **Tools**: Capabilities it can use (e.g., Search, Calculator). in this app, we use **Composio** for tooling.

### 2. Processes (The "Brain")
The **Process** determines how agents collaborate.

*   **Sequential (Default)**
    *   **Flow**: Linear execution (Task 1 → Task 2 → Task 3).
    *   **Output**: Task 1 output becomes context for Task 2.
    *   **Best for**: Defined pipelines where A leads to B.

*   **Hierarchical (Supervisor)**
    *   **Flow**: A **Manager Agent** (created automatically) oversees worker agents.
    *   **Behavior**: The Manager plans, delegates tasks, reviews outputs, and synthesizes results.
    *   **Best for**: Complex goals where a manager needs to coordinate multiple workers dynamically.

### 3. Memory Systems
CrewAI uses RAG (Retrieval-Augmented Generation) to give agents context.

| Memory Type | Scope | Function |
| :--- | :--- | :--- |
| **Short-Term** | Run-scoped | Agents share context *during* the current execution. |
| **Long-Term** | Persistent | Agents recall findings from *past* runs (stored in local DB). |
| **Entity** | Fact-based | Remembers specific facts about entities (dates, prices, names). |

> **Note**: Memory requires an embedding model. If running locally with Ollama without an OpenAI key, memory features may be limited unless a local embedder is configured.

---

## 🚀 Getting Started

### Prerequisites
*   **Python 3.10+**
*   **Node.js 18+**
*   **Ollama** (running locally with `mistral` model)

### Installation

1.  **Backend Setup**
    ```powershell
    # Create virtual env
    python -m venv venv
    .\venv\Scripts\Activate.ps1

    # Install dependencies
    pip install crewai langchain_openai composio-crewai fastapi uvicorn python-dotenv sse-starlette httpx
    ```

2.  **Frontend Setup**
    ```powershell
    cd frontend
    npm install
    ```

3.  **Environment Variables (`.env`)**
    ```env
    OPENAI_API_KEY=NA  # For local Ollama
    OPENAI_BASE_URL=http://localhost:11434/v1
    COMPOSIO_API_KEY=your_key_here  # Optional for search tools
    CREWAI_TRACING_ENABLED=false
    ```

---

## 🏃 Running the Application

You need two terminals running simultaneously:

**Terminal 1: Backend**
```powershell
.\venv\Scripts\python.exe -m uvicorn server:app --port 8000 --reload
```

**Terminal 2: Frontend**
```powershell
cd frontend
npm run dev
```

Open **http://localhost:3000** in your browser.

---

## 🎮 Features Guide

### 1. Model Selection
*   Choose any local Ollama model (e.g., `mistral`, `llama3`).
*   **Tip**: Use models > 7B params (like Mistral) for best results. Smaller models (e.g., `granite4:350m`) struggle with tool calling.

### 2. Process Configuration
*   **Sequential**: Agents run one after another. Good for simple workflows.
*   **Hierarchical**: A manager agent coordinates. Good for complex research + writing tasks.

### 3. Temperature Control
*   **0.0 - 0.3**: Focused, deterministic, factual (Good for coding/data).
*   **0.7 - 0.9**: Creative, expressive (Good for writing/brainstorming).

### 4. Agent Configuration
*   **Role/Goal/Backstory**: Define the agent's persona.
*   **Search**: Enable to give the agent web search capabilities (requires Composio key).

### 5. Observability
*   Top panel shows **Live Logs**: See exactly what the agent is thinking ("Thinking..."), what tools it calls ("Calling search..."), and the results.
*   **Abort**: Stop a running crew instantly.
*   **Download Report**: Get a Markdown file with full run details.

---

## 🛠️ Troubleshooting

*   **Agents not searching?**
    *   Ensure `mistral` or larger model is selected. Small models often fail to call tools.
    *   Check `COMPOSIO_API_KEY` in `.env`.

*   **Memory error?**
    *   If using local Ollama without an OpenAI key, disable Memory or configure a local embedder in Python.

*   **"Connection Refused"?**
    *   Ensure Backend is running on port 8000.
    *   Ensure Ollama is running (`ollama serve`).
