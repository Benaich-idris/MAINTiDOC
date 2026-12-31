"""Vision-Language Model (VLM) analysis package for MAINTiDOC (Étape 2 — L2.1)."""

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
    "build_rag_query_from_vision",
]
