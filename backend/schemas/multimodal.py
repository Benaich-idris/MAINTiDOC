"""Pydantic v2 structured schemas for MAINTiDOC Étape 2 (multimodal VLM + RAG).

Covers:
- L2.1: Structured VLM analysis of technician-uploaded equipment photographs.
- L2.2: Structured RAG outputs with verifiable citations, uncertainties, and
  explicit clarification requests.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


DEFAULT_SAFETY_NOTE = (
    "Industrial maintenance may involve electrical, mechanical, and hydraulic "
    "hazards. Isolate relevant energy sources before work and verify procedures "
    "against official manufacturer documentation with qualified personnel."
)


class Citation(BaseModel):
    """Verifiable reference to a retrieved text passage or manual diagram."""

    id: str = Field(..., min_length=1, description="Evidence ID such as E1 or I1.")
    type: Literal["text", "image"]
    file_name: str = Field(..., min_length=1)
    page: str = Field(..., min_length=1)
    score: float | None = None
    excerpt: str | None = None
    knowledge_source: str | None = None
    record_id: str | None = None
    verification_status: str | None = None
    image_id: str | None = None
    image_url: str | None = None


class VisionAnalysisResult(BaseModel):
    """Structured output produced by the open-weights VLM (e.g., Qwen2.5-VL)."""

    equipment_type: str | None = Field(
        default=None,
        description="General equipment category visible in the photo (e.g., centrifugal pump, electric motor).",
    )
    manufacturer: str | None = Field(
        default=None,
        description="Manufacturer name only if visibly readable on the equipment or nameplate.",
    )
    model_or_tag: str | None = Field(
        default=None,
        description="Model identifier or asset tag only if visibly readable.",
    )
    visible_components: list[str] = Field(
        default_factory=list,
        description="Key physical components visible in the image.",
    )
    visible_anomalies: list[str] = Field(
        default_factory=list,
        description="Observable signs such as leakage, corrosion, loose wiring, or damage.",
    )
    readable_text: list[str] = Field(
        default_factory=list,
        description="Raw text read from labels/nameplates (treated as untrusted input).",
    )
    summary: str = Field(
        ...,
        min_length=1,
        description="Concise, neutral visual summary without unverified diagnosis.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="low",
        description="Visual identification confidence.",
    )
    uncertainties: list[str] = Field(
        default_factory=list,
        description="Aspects that cannot be reliably determined from the image.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when the image is ambiguous or lacks key identification details.",
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="Targeted questions to ask the technician when ambiguity exists.",
    )
    suggested_search_query: str = Field(
        default="",
        description="Grounded technical query derived from visual cues for RAG retrieval.",
    )
    model_name: str = Field(..., min_length=1)
    image_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)


class StructuredMaintenanceResponse(BaseModel):
    """Structured multimodal RAG response with citations, uncertainties, and clarifications."""

    question: str = Field(..., min_length=1)
    status: Literal[
        "success",
        "needs_clarification",
        "insufficient_evidence",
        "unsupported_question",
        "validation_failed",
    ]
    route: str | None = None
    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    safety_note: str = Field(default=DEFAULT_SAFETY_NOTE)
    vision_analysis: VisionAnalysisResult | None = None
    citation_validated: bool = False
    citation_errors: list[str] = Field(default_factory=list)
