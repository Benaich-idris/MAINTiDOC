
"""
MAINTiDOC — FastAPI integration for the LangGraph agent.

Preserves the existing API and adds POST /agent/ask.

Run:
    poetry run uvicorn backend.api.agent_main:app \
        --host 127.0.0.1 --port 8000
"""

import logging
from threading import Lock
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.api.main import app
from backend.agents.maintenance_agent import MaintenanceAgent


# ============================================================
# CONFIGURATION
# ============================================================

logger = logging.getLogger("maintidoc.agent_api")

_agent = None
_agent_lock = Lock()

router = APIRouter(prefix="/agent", tags=["Agentic RAG"])


# ============================================================
# REQUEST / RESPONSE SCHEMAS
# ============================================================

class AgentAskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Industrial maintenance question",
    )


class AgentSource(BaseModel):
    id: str
    type: Literal["text", "image"]
    file_name: str
    page: str
    score: float | None = None
    knowledge_source: str | None = None
    record_id: str | None = None
    verification_status: str | None = None


class AgentAskResponse(BaseModel):
    question: str
    status: str
    route: str | None
    answer: str
    citation_validated: bool
    citation_errors: list[str] = Field(default_factory=list)
    sources: list[AgentSource] = Field(default_factory=list)


# ============================================================
# LAZY AGENT INITIALIZATION
# ============================================================

def get_agent() -> MaintenanceAgent:
    """
    Load the agent only when first needed.

    Initialization and inference are serialized by the
    same lock to avoid duplicate model loading and
    overlapping GPU-heavy requests.
    """

    global _agent

    if _agent is None:
        logger.info("Loading MAINTiDOC LangGraph agent...")
        _agent = MaintenanceAgent()
        logger.info("MAINTiDOC agent initialized.")

    return _agent


def process_agent_question(
    question: str,
) -> dict[str, Any]:
    """
    Synchronous inference executed from a thread pool.

    One request runs at a time to reduce GPU memory
    pressure on the GTX 1650 Ti.
    """

    with _agent_lock:
        agent = get_agent()
        return agent.ask(question)


# ============================================================
# ROUTES
# ============================================================

@router.post(
    "/ask",
    response_model=AgentAskResponse,
    summary="Ask the multimodal LangGraph maintenance agent",
)
async def ask_agent(
    request: AgentAskRequest,
):
    question = request.question.strip()

    if len(question) < 3:
        raise HTTPException(
            status_code=422,
            detail="Question must contain at least 3 characters.",
        )

    try:
        result = await run_in_threadpool(
            process_agent_question,
            question,
        )

    except Exception:
        logger.exception("MAINTiDOC agent request failed.")

        raise HTTPException(
            status_code=503,
            detail=(
                "The maintenance agent is unavailable. "
                "Verify Ollama, PostgreSQL and the local models."
            ),
        )

    validated = bool(
        result.get("citation_validated", False)
    )

    sources = []

    for source in result.get("sources", []):
        if source.get("type") not in {"text", "image"}:
            continue

        sources.append(
            AgentSource(
                id=str(source.get("id", "")),
                type=source["type"],
                file_name=str(
                    source.get("file_name", "Unknown")
                ),
                page=str(source.get("page", "?")),
                score=source.get("score"),
                knowledge_source=source.get(
                    "knowledge_source"
                ),
                record_id=source.get("record_id"),
                verification_status=source.get(
                    "verification_status"
                ),
            )
        )

    return AgentAskResponse(
        question=question,
        status=(
            "success"
            if validated
            else "citation_validation_failed"
        ),
        route=result.get("route"),
        answer=result.get("answer", ""),
        citation_validated=validated,
        citation_errors=result.get(
            "citation_errors", []
        ),
        sources=sources,
    )


@router.get(
    "/health",
    summary="Check agent initialization state",
)
async def agent_health():
    return {
        "status": "ready" if _agent is not None else "not_loaded",
        "agent_initialized": _agent is not None,
        "agent_type": "LangGraph",
        "retrieval": [
            "verified_troubleshooting",
            "pgvector_pdf",
            "clip_image",
        ],
    }


# ============================================================
# REGISTER AGENT ROUTES ON EXISTING APPLICATION
# ============================================================

app.include_router(router)
