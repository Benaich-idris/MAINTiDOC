
"""
MAINTiDOC — FastAPI Agent and Indexed Image Delivery

Endpoints:
    POST /agent/ask
    GET  /agent/health
    GET  /agent/images/{image_id}

Run:
    poetry run uvicorn backend.api.agent_main:app \
        --host 127.0.0.1 --port 8000
"""

import logging
import os
import re

from pathlib import Path
from threading import Lock
from typing import Any, Literal

import psycopg

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from pydantic import BaseModel, Field

from backend.api.main import app
from backend.agents.maintenance_agent import MaintenanceAgent
from backend.schemas.multimodal import StructuredMaintenanceResponse
from backend.vision.photo_rag import analyze_photo_and_answer
from backend.vision.vlm_analyzer import MAX_IMAGE_BYTES, VLMAnalyzer


# ============================================================
# CONFIGURATION
# ============================================================

logger = logging.getLogger("maintidoc.agent_api")

BASE_DIR = Path(__file__).resolve().parents[2]

IMAGE_ROOT = (
    BASE_DIR / "data" / "processed" / "pdf_images"
).resolve()

IMAGE_TABLE = "maintidoc_pdf_images"

ALLOWED_IMAGE_EXTENSIONS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,200}$")

_agent = None
_uploaded_agent = None
_vlm_analyzer = None
_agent_lock = Lock()

router = APIRouter(
    prefix="/agent",
    tags=["Agentic RAG"],
)


# ============================================================
# REQUEST / RESPONSE SCHEMAS
# ============================================================

class AgentAskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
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

    # Image-specific fields.
    image_id: str | None = None
    image_url: str | None = None


class AgentAskResponse(BaseModel):
    question: str
    status: str
    route: str | None
    answer: str
    citation_validated: bool
    citation_errors: list[str] = Field(
        default_factory=list
    )
    sources: list[AgentSource] = Field(
        default_factory=list
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_database_connection():

    password = os.getenv("MAINTIDOC_PG_PASSWORD")

    if not password:
        raise RuntimeError(
            "MAINTIDOC_PG_PASSWORD is not configured."
        )

    return psycopg.connect(
        dbname=os.getenv(
            "MAINTIDOC_PG_DB", "maintidoc"
        ),
        user=os.getenv(
            "MAINTIDOC_PG_USER", "maintidoc"
        ),
        password=password,
        host=os.getenv(
            "MAINTIDOC_PG_HOST", "127.0.0.1"
        ),
        port=int(os.getenv(
            "MAINTIDOC_PG_PORT", "5433"
        )),
        connect_timeout=10,
    )


# ============================================================
# AGENT INITIALIZATION
# ============================================================

def get_agent() -> MaintenanceAgent:

    global _agent

    if _agent is None:

        logger.info("Initializing MAINTiDOC agent...")

        _agent = MaintenanceAgent()

        logger.info("MAINTiDOC agent initialized.")

    return _agent


def process_agent_question(
    question: str
) -> dict[str, Any]:

    # Prevent overlapping GPU-heavy inference.
    with _agent_lock:

        agent = get_agent()

        return agent.ask(question)


# ============================================================
# PREPARE API SOURCES
# ============================================================

def prepare_api_sources(raw_sources):

    sources = []

    for source in raw_sources:

        source_type = source.get("type")

        if source_type not in ("text", "image"):
            continue

        image_id = None
        image_url = None

        if source_type == "image":

            image_path = source.get("image_path")

            if image_path:

                # The filename stem is the indexed image ID.
                # The image endpoint independently verifies
                # this ID against PostgreSQL.
                candidate_id = Path(image_path).stem

                if IMAGE_ID_PATTERN.fullmatch(candidate_id):
                    image_id = candidate_id
                    image_url = (
                        f"/agent/images/{image_id}"
                    )

        sources.append(
            AgentSource(
                id=str(source.get("id", "")),
                type=source_type,
                file_name=str(
                    source.get("file_name", "Unknown")
                ),
                page=str(
                    source.get("page", "?")
                ),
                score=source.get("score"),
                knowledge_source=source.get(
                    "knowledge_source"
                ),
                record_id=source.get("record_id"),
                verification_status=source.get(
                    "verification_status"
                ),
                image_id=image_id,
                image_url=image_url,
            )
        )

    return sources


# ============================================================
# ASK AGENT
# ============================================================

@router.post(
    "/ask",
    response_model=AgentAskResponse,
    summary="Ask the multimodal maintenance agent",
)
async def ask_agent(
    request: AgentAskRequest,
):

    question = request.question.strip()

    if len(question) < 3:
        raise HTTPException(
            status_code=422,
            detail="Question must contain 3 or more characters.",
        )

    try:

        result = await run_in_threadpool(
            process_agent_question,
            question,
        )

    except Exception:

        logger.exception("Agent request failed.")

        raise HTTPException(
            status_code=503,
            detail=(
                "Maintenance agent unavailable. "
                "Check Ollama and PostgreSQL."
            ),
        )

    validated = bool(
        result.get("citation_validated", False)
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
        sources=prepare_api_sources(
            result.get("sources", [])
        ),
    )


def get_vlm_analyzer() -> VLMAnalyzer:

    global _vlm_analyzer

    if _vlm_analyzer is None:
        _vlm_analyzer = VLMAnalyzer()

    return _vlm_analyzer


def process_photo_analysis(
    image_bytes: bytes,
    question: str | None = None,
    document_id: str | None = None,
) -> StructuredMaintenanceResponse:

    global _uploaded_agent

    # Serialize GPU-heavy VLM + LLM inference.
    with _agent_lock:
        analyzer = get_vlm_analyzer()

        if document_id:
            from backend.agents.uploaded_document_agent import (
                UploadedDocumentAgent,
                load_uploaded_metadata,
            )

            load_uploaded_metadata(document_id)
            if _uploaded_agent is None:
                _uploaded_agent = UploadedDocumentAgent()

            def _rag_fn(query: str) -> dict[str, Any]:
                return _uploaded_agent.ask(query, document_id)
        else:
            def _rag_fn(query: str) -> dict[str, Any]:
                return get_agent().ask(query)

        return analyze_photo_and_answer(
            image_bytes,
            user_question=question,
            analyzer=analyzer,
            rag_fn=_rag_fn,
        )


@router.post(
    "/analyze-image",
    response_model=StructuredMaintenanceResponse,
    summary="Analyze an equipment photograph with VLM + multimodal RAG",
)
async def analyze_equipment_photo(
    file: UploadFile = File(...),
    question: str = Form(default=""),
    document_id: str | None = Form(default=None),
):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="Uploaded image file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=422,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    cleaned_doc_id = (document_id or "").strip() or None
    cleaned_question = question.strip() or None

    try:
        return await run_in_threadpool(
            process_photo_analysis,
            image_bytes,
            cleaned_question,
            cleaned_doc_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Equipment photo analysis failed.")
        raise HTTPException(
            status_code=503,
            detail=(
                "Equipment photo analysis unavailable. "
                "Check Ollama (qwen2.5vl) and PostgreSQL."
            ),
        ) from exc


# ============================================================
# IMAGE RETRIEVAL
# ============================================================

def resolve_indexed_image(image_id: str):
    """
    Retrieve the image path using its database ID.

    Security:
    - Reject malformed IDs.
    - Only fetch paths from our image index.
    - Ensure paths remain inside IMAGE_ROOT.
    - Check image extension and filename identity.
    """

    if not IMAGE_ID_PATTERN.fullmatch(image_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid image identifier.",
        )

    try:

        with get_database_connection() as conn:

            with conn.cursor() as cursor:

                cursor.execute(
                    f"""
                    SELECT image_path
                    FROM {IMAGE_TABLE}
                    WHERE image_id = %s
                    LIMIT 1;
                    """,
                    (image_id,),
                )

                row = cursor.fetchone()

    except psycopg.Error:

        logger.exception("Image database lookup failed.")

        raise HTTPException(
            status_code=503,
            detail="Image database unavailable.",
        )

    if not row:
        raise HTTPException(
            status_code=404,
            detail="Indexed image not found.",
        )

    image_path = Path(row[0]).resolve()

    if not image_path.is_relative_to(IMAGE_ROOT):
        logger.error(
            "Image path outside permitted directory."
        )

        raise HTTPException(
            status_code=403,
            detail="Image access denied.",
        )

    if image_path.stem != image_id:
        raise HTTPException(
            status_code=403,
            detail="Image identifier mismatch.",
        )

    media_type = ALLOWED_IMAGE_EXTENSIONS.get(
        image_path.suffix.lower()
    )

    if not media_type:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image type.",
        )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Indexed image file is missing.",
        )

    return image_path, media_type


@router.get(
    "/images/{image_id}",
    summary="Display an indexed manufacturer PDF image",
)
async def get_indexed_image(image_id: str):

    image_path, media_type = await run_in_threadpool(
        resolve_indexed_image,
        image_id,
    )

    return FileResponse(
        path=str(image_path),
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )


# ============================================================
# HEALTH
# ============================================================

@router.get(
    "/health",
    summary="Agent initialization status",
)
async def agent_health():

    return {
        "status": (
            "ready"
            if _agent is not None
            else "not_loaded"
        ),
        "agent_initialized": _agent is not None,
        "agent_type": "LangGraph",
        "image_delivery": "enabled",
        "retrieval": [
            "verified_troubleshooting",
            "pgvector_pdf",
            "clip_image",
        ],
    }


# ============================================================
# REGISTER ROUTES
# ============================================================

app.include_router(router)
