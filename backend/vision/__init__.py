"""Vision-Language Model (VLM) analysis package for MAINTiDOC (Étape 2 — L2.1 / L2.2)."""

from backend.vision.photo_rag import analyze_photo_and_answer
from backend.vision.vlm_analyzer import (
    DEFAULT_VISION_MODEL,
    VLMAnalyzer,
    VLMConfig,
    analyze_equipment_image,
    build_rag_query_from_vision,
)

__all__ = [
    "DEFAULT_VISION_MODEL",
    "VLMAnalyzer",
    "VLMConfig",
    "analyze_equipment_image",
    "analyze_photo_and_answer",
    "build_rag_query_from_vision",
]
