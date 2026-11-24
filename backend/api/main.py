
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Locate existing MAINTiDOC retrieval modules.
RETRIEVAL_DIR = Path(__file__).resolve().parents[1] / "retrieval"
sys.path.insert(0, str(RETRIEVAL_DIR))

from semantic_search import initialize_search
from fault_classifier import classify_fault
from verified_knowledge import VerifiedKnowledge

from hybrid_search import search_troubleshooting

from rag_answer import (
    build_evidence,
    build_verified_evidence,
    check_evidence_relevance,
    generate_answer,
    format_unsupported_answer,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("maintidoc")

STATE = {}


# =====================================================
# APPLICATION INITIALIZATION
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Initializing MAINTiDOC...")

    model, client = initialize_search()

    verified = VerifiedKnowledge(model)

    STATE["model"] = model
    STATE["client"] = client
    STATE["verified"] = verified

    logger.info("MAINTiDOC is ready.")

    yield

    STATE.clear()


app = FastAPI(
    title="MAINTiDOC API",
    description=(
        "Industrial maintenance assistant using "
        "verified RAG and manufacturer documentation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# =====================================================
# REQUEST AND RESPONSE MODELS
# =====================================================

class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
    )


class QuestionResponse(BaseModel):
    question: str
    status: str
    equipment_family: str | None = None
    fault_category: str | None = None
    knowledge_source: str | None = None
    answer: str
    sources: list[dict] = Field(default_factory=list)


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/")
def root():
    return {
        "application": "MAINTiDOC",
        "status": "running",
        "version": "0.1.0",
    }


@app.get("/health")
def health():
    return {
        "status": "ready" if STATE else "not_ready",
        "verified_records": (
            len(STATE["verified"].records)
            if STATE else 0
        ),
    }


# =====================================================
# CAPACITOR SAFETY EXCLUSION
# =====================================================

def is_quarantined(record):
    cause = str(record.get("cause", "")).lower()

    return "capacitor" in cause


# =====================================================
# MAINTENANCE QUESTION ENDPOINT
# =====================================================

@app.post(
    "/ask",
    response_model=QuestionResponse,
)
def ask_maintenance_question(request: QuestionRequest):

    if not STATE:
        raise HTTPException(
            status_code=503,
            detail="MAINTiDOC is not initialized.",
        )

    question = request.question.strip()

    if len(question) < 3:
        raise HTTPException(
            status_code=422,
            detail="Question is too short.",
        )

    model = STATE["model"]
    client = STATE["client"]
    verified = STATE["verified"]

    try:
        # STEP 1 — Automatic fault classification
        classification = classify_fault(question)

        family = classification["equipment_family"]
        category = classification["fault_category"]

        if category == "unknown" or family is None:
            return QuestionResponse(
                question=question,
                status="clarification_required",
                answer=(
                    "Unable to identify exactly one supported "
                    "maintenance fault. "
                    + classification.get("reason", "")
                ),
            )

        # STEP 2 — Select knowledge source
        verified_categories = {
            record["fault_category"]
            for record in verified.records
            if record["equipment_family"] == family
        }

        if category in verified_categories:

            knowledge_source = "human_verified"

            records = verified.search(
                question=question,
                equipment_family=family,
                fault_category=category,
                top_k=5,
            )

            records = [
                record for record in records
                if not is_quarantined(record)
            ]

            evidence = build_verified_evidence(records)

        else:

            knowledge_source = "structured_qdrant"

            results = search_troubleshooting(
                query=question,
                model=model,
                client=client,
                equipment_family=family,
                fault_category=category,
                top_k=5,
            )

            results = [
                point for point in results
                if not is_quarantined(point.payload or {})
            ]

            evidence = build_evidence(results)

        # STEP 3 — Relevance filtering
        relevant, reason = check_evidence_relevance(
            question,
            evidence,
        )

        if not relevant:
            return QuestionResponse(
                question=question,
                status="insufficient_evidence",
                equipment_family=family,
                fault_category=category,
                knowledge_source=knowledge_source,
                answer=format_unsupported_answer(
                    question,
                    reason,
                ),
            )

        # STEP 4 — Generate grounded answer
        answer = generate_answer(
            question,
            relevant,
        )

        # STEP 5 — Prepare source metadata
        sources = []

        for record in relevant:
            sources.append({
                "citation": record["citation"],
                "document": record["document"],
                "page": record["page"],
                "cause": record["cause"],
            })

        return QuestionResponse(
            question=question,
            status="success",
            equipment_family=family,
            fault_category=category,
            knowledge_source=knowledge_source,
            answer=answer,
            sources=sources,
        )

    except Exception:
        logger.exception("MAINTiDOC request failed")

        raise HTTPException(
            status_code=500,
            detail="Maintenance analysis failed.",
        )
