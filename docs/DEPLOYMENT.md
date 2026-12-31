# MAINTiDOC — Installation & Deployment Guide (L4.3)

## 1. Prerequisites

- **Python 3.13** & **Poetry**
- **Docker Desktop** (with Docker Compose v2)
- **Ollama** running locally with required open-weights models:
  ```powershell
  ollama pull qwen2.5:7b
  ollama pull qwen2.5vl:3b
  ollama pull llama3.2:3b
  ```
- Optional (for Telegram Bot): a bot token from `@BotFather`.

## 2. Configure Environment Secrets

Copy the sanitized template and set your own local secrets (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Key variables in `.env`:
- `MAINTIDOC_PG_PASSWORD`: PostgreSQL password
- `MAINTIDOC_APPROVAL_SECRET`: random HMAC-SHA256 secret used to bind MCP ticket approval tokens
- `TELEGRAM_BOT_TOKEN`: Telegram bot token (only needed when running the Telegram bot)
- `MAINTIDOC_TELEGRAM_USER_MAP`: JSON mapping of Telegram numeric user IDs to authorized MAINTiDOC identities (e.g. `{"123456789":"tech_alice"}`). Unmapped Telegram accounts are rejected server-side (`HTTP 403`).

## 3. Start Core Infrastructure with Docker Compose

Starts **Qdrant** (`6333`), **PostgreSQL 17 + pgvector** (`5433`), **MinIO** (`9000` / console `9001`), and **MLflow** (`5000`):

```powershell
docker compose up -d
docker compose ps
```

## 4. Run the Application

### Option A — Local Poetry Processes (Recommended for GPU CUDA acceleration on Windows)

```powershell
# Terminal 1 — Unified FastAPI backend (RAG + VLM + Dynamic PDF + MCP HITL)
poetry run uvicorn backend.api.document_ask_main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit Web UI (http://localhost:8501)
poetry run streamlit run frontend/agent_app.py

# Terminal 3 — Telegram Bot (optional)
poetry run python -m bot.telegram_bot
```

### Option B — Full Containerized Stack

```powershell
docker compose --profile full up -d --build
```

## 5. Verify Installation

```powershell
# Run automated unit, MCP, workflow, bot, and security tests
poetry run python -m unittest discover -s tests -v

# Check FastAPI OpenAPI docs
# http://127.0.0.1:8000/docs
```

## 6. Standalone MCP Stdio Server

The maintenance MCP server can also be launched directly over JSON-RPC 2.0 stdio:

```powershell
poetry run python -m backend.mcp.maintenance_server
```
