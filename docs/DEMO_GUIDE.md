# MAINTiDOC — Final Demonstration & Defense Script (L4.7)

This guide walks through a complete end-to-end demonstration of all four roadmap stages (V1 → V4).

## 1. Start Infrastructure & Application

```powershell
# 1. Start Qdrant, PostgreSQL+pgvector, MinIO, MLflow
docker compose up -d
docker compose ps

# 2. Terminal A — Unified FastAPI backend (http://127.0.0.1:8000/docs)
$env:MAINTIDOC_PG_PASSWORD = "maintidoc_local_dev"
poetry run uvicorn backend.api.document_ask_main:app --host 127.0.0.1 --port 8000

# 3. Terminal B — Streamlit Web UI (http://localhost:8501)
poetry run streamlit run frontend/agent_app.py

# 4. Terminal C (optional) — Telegram Bot
$env:TELEGRAM_BOT_TOKEN = "<your-bot-token>"
poetry run python -m bot.telegram_bot
```

## 2. Live Demo Scenarios

1. **Étape 1 (V1 — Text RAG & Document Isolation):**
   - Ask *"What are the possible causes and remedies when a Grundfos CR pump does not run?"* → sourced answer with `[T1]` page 30 references.
   - Switch to *Uploaded PDF*, select `grundfos_cre_manual.pdf`, ask an ABB motor question → explicit abstention (document isolation).
2. **Étape 2 (V2 — Multimodal Photo VLM & Adapted Reranker):**
   - Open **📷 Analyze an equipment photograph (V2 multimodal)** in Streamlit.
   - Upload a clear pump photo → `qwen2.5vl:3b` inspection + grounded manual citations + `uncertainties`.
   - Upload a blurry/dark photo → explicit `needs_clarification` response with follow-up questions (0 fabricated citations).
   - Present [reranker_comparison_20261231_173340_UTC.md](../reports/evaluation/reranker_comparison_20261231_173340_UTC.md): held-out `nDCG@5` improved from `0.6224` (no reranker) → `0.6942` (base) → **`0.7316`** (adapted v1), and `MRR@10` from `0.6057` → `0.6707` → **`0.7102`** across EN and FR on unseen manuals.
3. **Étape 3 (V3 — Agentic LangGraph & MCP HITL Tickets):**
   - Open **🛠️ Maintenance History & Ticket Approval (MCP / LangGraph V3)** in Streamlit.
   - As `tech_alice`, load MCP history & open tickets for `PUMP-CR15-01`.
   - Propose a ticket draft → LangGraph pauses at `interrupt_before=["execute_create_ticket"]` (`status: awaiting_approval`, no ticket created yet).
   - Click **Approve exact draft & create ticket** → HMAC-SHA256 content+user-bound token issued → ticket created via MCP `create_ticket`. Re-approval is idempotent.
   - Switch to `viewer_charlie` → history read succeeds, ticket draft is blocked (`HTTP 403`).
4. **Étape 4 (V4 — Telegram Bot, Security & 150-Scenario Evaluation):**
   - Demonstrate `/start`, `/ask`, `/analyze` (with photo), `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel`.
   - Run automated verification live:
     ```powershell
     poetry run python -m unittest discover -s tests -v
     poetry run python evaluation/evaluate_v4_scenarios.py
     ```
   - Review [v4_150_scenarios_20261231_181535_UTC.md](../reports/evaluation/v4_150_scenarios_20261231_181535_UTC.md) (**150/150 scenarios passing**).
