"""MAINTiDOC Étape 2 (L2.2 / L2.6) — Photo-to-Multimodal-RAG orchestration.

Connects the L2.1 VLM analyzer to the multimodal RAG agent and returns a
validated ``StructuredMaintenanceResponse`` with citations, uncertainties, and
explicit clarification questions when the photograph is ambiguous.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from backend.schemas.multimodal import (
    Citation,
    DEFAULT_SAFETY_NOTE,
    StructuredMaintenanceResponse,
    VisionAnalysisResult,
)
from backend.vision.vlm_analyzer import (
    VLMAnalyzer,
    build_rag_query_from_vision,
)

IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,200}$")


def _sources_to_citations(raw_sources: list[dict[str, Any]]) -> list[Citation]:
    """Convert raw agent source dicts into typed Pydantic Citation records."""
    citations: list[Citation] = []
    for source in raw_sources or []:
        source_type = source.get("type")
        if source_type not in ("text", "image"):
            continue

        image_id = source.get("image_id")
        image_url = source.get("image_url")
        if source_type == "image" and not image_id:
            image_path = source.get("image_path")
            if image_path:
                candidate = Path(image_path).stem
                if IMAGE_ID_PATTERN.fullmatch(candidate):
                    image_id = candidate
                    image_url = f"/agent/images/{image_id}"

        citations.append(
            Citation(
                id=str(source.get("id", "?")),
                type=source_type,
                file_name=str(source.get("file_name", "Unknown")),
                page=str(source.get("page", "?")),
                score=source.get("score"),
                excerpt=source.get("excerpt"),
                knowledge_source=source.get("knowledge_source"),
                record_id=source.get("record_id"),
                verification_status=source.get("verification_status"),
                image_id=image_id,
                image_url=image_url,
            )
        )
    return citations


def _should_request_clarification_before_rag(
    vision: VisionAnalysisResult,
    user_question: str | None,
) -> bool:
    """Stop early for clarification when the photo is too ambiguous to ground safely."""
    has_question = bool(user_question and user_question.strip())
    if vision.confidence == "low" and vision.equipment_type is None and vision.manufacturer is None:
        return True
    if vision.needs_clarification and not has_question:
        return True
    return False


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            out.append(text)
    return out


def analyze_photo_and_answer(
    image_bytes: bytes,
    *,
    user_question: str | None = None,
    analyzer: VLMAnalyzer | None = None,
    rag_fn: Callable[[str], dict[str, Any]],
) -> StructuredMaintenanceResponse:
    """Run L2.1 VLM inspection and L2.2 multimodal RAG with structured Pydantic output."""
    vlm = analyzer or VLMAnalyzer()
    vision = vlm.analyze_bytes(image_bytes, user_question=user_question)
    display_question = (
        user_question.strip()
        if user_question and user_question.strip()
        else vision.suggested_search_query or "Analyze uploaded equipment photograph"
    )

    if _should_request_clarification_before_rag(vision, user_question):
        clarifications = list(vision.clarification_questions) or [
            "Please share the equipment manufacturer and model (or a clearer photo of the nameplate).",
            "What specific fault, alarm, or maintenance procedure are you checking?",
        ]
        uncertainties = list(vision.uncertainties) or [
            "Visual evidence from the photograph is insufficient to identify the exact equipment or manual."
        ]
        answer = (
            f"Visual observation: {vision.summary}\n\n"
            "The photograph does not provide enough unambiguous detail to retrieve a "
            "reliable manual procedure. Please clarify the points below before proceeding."
        )
        return StructuredMaintenanceResponse(
            question=display_question,
            status="needs_clarification",
            route="vision_only",
            answer=answer,
            citations=[],
            uncertainties=_dedupe_preserve_order(uncertainties),
            clarification_questions=_dedupe_preserve_order(clarifications),
            safety_note=DEFAULT_SAFETY_NOTE,
            vision_analysis=vision,
            citation_validated=False,
            citation_errors=[],
        )

    rag_query = build_rag_query_from_vision(vision, user_question)
    rag_result = rag_fn(rag_query)

    citations = _sources_to_citations(rag_result.get("sources", []))
    validated = bool(rag_result.get("citation_validated", False))
    citation_errors = [str(e) for e in (rag_result.get("citation_errors") or [])]

    raw_status = rag_result.get("status")
    if raw_status in {
        "success",
        "needs_clarification",
        "insufficient_evidence",
        "unsupported_question",
        "validation_failed",
    }:
        status = raw_status
    elif validated:
        status = "success"
    elif not citations:
        status = "insufficient_evidence"
    else:
        status = "validation_failed"

    uncertainties = list(vision.uncertainties)
    if vision.model_or_tag is None:
        uncertainties.append(
            "Exact model number or asset tag was not readable in the photograph; "
            "verify that the cited manual applies to your exact unit."
        )
    if vision.confidence != "high":
        uncertainties.append(
            f"Visual identification confidence is {vision.confidence}; confirm the equipment details."
        )

    clarifications = list(vision.clarification_questions)
    if status in {"insufficient_evidence", "unsupported_question", "validation_failed"} and not clarifications:
        clarifications.append(
            "Can you confirm the exact manufacturer/model or upload the corresponding maintenance manual?"
        )

    answer = str(rag_result.get("answer") or "").strip()
    if not answer:
        answer = (
            f"Visual observation: {vision.summary}\n\n"
            "No grounded maintenance guidance could be generated from the current documentation."
        )

    return StructuredMaintenanceResponse(
        question=display_question,
        status=status,
        route=rag_result.get("route") or "multimodal_photo",
        answer=answer,
        citations=citations,
        uncertainties=_dedupe_preserve_order(uncertainties),
        clarification_questions=_dedupe_preserve_order(clarifications),
        safety_note=DEFAULT_SAFETY_NOTE,
        vision_analysis=vision,
        citation_validated=validated,
        citation_errors=citation_errors,
    )
