"""MAINTiDOC Step 78.3: document-isolated API.

Run from project root:
poetry run uvicorn backend.api.document_ask_main:app --host 127.0.0.1 --port 8000
"""
import logging
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.api.index_main import app
from backend.api.mcp_main import router as mcp_router
from backend.agents.uploaded_document_agent import (
    UploadedDocumentAgent,
    load_uploaded_metadata,
)

logger = logging.getLogger("maintidoc.document_ask")
router = APIRouter(prefix="/documents", tags=["Dynamic PDF Documents"])
_agent = None
_agent_lock = Lock()


class DocumentAskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class DocumentSource(BaseModel):
    id: str
    type: Literal["text", "image"]
    file_name: str
    page: str
    score: float | None = None
    knowledge_source: str | None = None
    verification_status: str | None = None
    upload_document_id: str
    image_id: str | None = None
    image_url: str | None = None


class DocumentAskResponse(BaseModel):
    document_id: str
    file_name: str
    question: str
    status: str
    route: str | None = None
    answer: str
    citation_validated: bool
    citation_errors: list[str] = Field(default_factory=list)
    sources: list[DocumentSource] = Field(default_factory=list)


def classify_agent_status(result: dict) -> str:
    """Preserve intentional abstentions instead of calling them citation failures.

    The narrow fallback supports older agent replies that omitted a status.
    It only applies when no evidence was returned and the model explicitly
    reported a manufacturer mismatch; other failures stay failures.
    """
    status = result.get("status")
    if status in {
        "success", "unsupported_question", "insufficient_evidence",
        "validation_failed",
    }:
        return status
    if result.get("citation_validated"):
        return "success"
    answer = str(result.get("answer", "")).casefold()
    if (not result.get("sources") and
            "is not the manufacturer specified in your question" in answer):
        return "unsupported_question"
    return "validation_failed"


def process_question(question: str, document_id: str):
    global _agent
    with _agent_lock:
        if _agent is None:
            _agent = UploadedDocumentAgent()
        return _agent.ask(question, document_id)


@router.post("/{document_id}/ask", response_model=DocumentAskResponse,
             summary="Ask a question using only one uploaded PDF")
async def ask_uploaded_document(document_id: str, request: DocumentAskRequest):
    try:
        metadata = await run_in_threadpool(load_uploaded_metadata, document_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        result = await run_in_threadpool(process_question, request.question, document_id)
    except Exception as exc:
        logger.exception("Document-isolated agent request failed")
        raise HTTPException(
            status_code=503,
            detail="Document agent unavailable. Check PostgreSQL, Ollama and server logs.",
        ) from exc

    validated = bool(result.get("citation_validated"))
    return DocumentAskResponse(
        document_id=document_id,
        file_name=metadata.get("file_name", "uploaded.pdf"),
        question=request.question,
        status=classify_agent_status(result),
        route=result.get("route"),
        answer=result.get("answer", ""),
        citation_validated=validated,
        citation_errors=result.get("citation_errors", []),
        sources=[DocumentSource(**source) for source in result.get("sources", [])],
    )


app.include_router(router)
app.include_router(mcp_router)
