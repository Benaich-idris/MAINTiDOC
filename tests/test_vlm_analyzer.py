"""Unit tests for MAINTiDOC Étape 2 (L2.1) VLM image analysis module."""

from __future__ import annotations

import io
import json
import unittest

from PIL import Image

from backend.schemas.multimodal import (
    Citation,
    StructuredMaintenanceResponse,
)
from backend.vision.vlm_analyzer import (
    SYSTEM_PROMPT,
    VLMAnalyzer,
    VLMConfig,
    build_rag_query_from_vision,
    validate_and_prepare_image,
)


def _make_test_image(width: int = 320, height: int = 240, fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (width, height), color=(40, 90, 140))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestVLMAnalyzer(unittest.TestCase):
    def test_clear_equipment_photo_returns_structured_result(self) -> None:
        captured_payload: dict = {}

        def fake_transport(url: str, payload: dict, timeout: int) -> dict:
            captured_payload["url"] = url
            captured_payload["payload"] = payload
            captured_payload["timeout"] = timeout
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "equipment_type": "vertical multistage centrifugal pump",
                            "manufacturer": "Grundfos",
                            "model_or_tag": "CR 15-4",
                            "visible_components": ["shaft seal", "motor flange", "coupling guard"],
                            "visible_anomalies": ["water leakage around mechanical seal"],
                            "readable_text": ["GRUNDFOS CR 15-4"],
                            "summary": "Grundfos CR vertical pump with visible water leakage near the mechanical seal.",
                            "confidence": "high",
                            "uncertainties": ["Internal seal face wear cannot be verified externally."],
                            "needs_clarification": False,
                            "clarification_questions": [],
                            "suggested_search_query": "Grundfos CR pump mechanical seal leakage causes and remedy",
                        }
                    )
                }
            }

        analyzer = VLMAnalyzer(
            config=VLMConfig(ollama_url="http://127.0.0.1:11434", model_name="qwen2.5vl:3b"),
            transport=fake_transport,
        )
        result = analyzer.analyze_bytes(
            _make_test_image(),
            user_question="Why is this pump leaking near the top seal?",
        )

        self.assertEqual(result.equipment_type, "vertical multistage centrifugal pump")
        self.assertEqual(result.manufacturer, "Grundfos")
        self.assertEqual(result.model_or_tag, "CR 15-4")
        self.assertEqual(result.confidence, "high")
        self.assertFalse(result.needs_clarification)
        self.assertEqual(result.image_width, 320)
        self.assertEqual(result.image_height, 240)
        self.assertEqual(len(result.image_sha256), 64)
        self.assertIn("Grundfos CR", result.suggested_search_query)
        self.assertEqual(captured_payload["url"], "http://127.0.0.1:11434/api/chat")
        self.assertIn("format", captured_payload["payload"])
        self.assertEqual(captured_payload["payload"]["messages"][0]["content"], SYSTEM_PROMPT)

    def test_ambiguous_photo_forces_clarification(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: int) -> dict:
            return {
                "message": {
                    "content": "```json\n"
                    + json.dumps(
                        {
                            "equipment_type": "unknown",
                            "manufacturer": "N/A",
                            "model_or_tag": None,
                            "visible_components": ["metallic housing"],
                            "visible_anomalies": [],
                            "readable_text": [],
                            "summary": "Blurry close-up of a metallic industrial housing.",
                            "confidence": "low",
                            "uncertainties": ["Image is out of focus and nameplate is not visible."],
                            "needs_clarification": False,
                            "clarification_questions": [],
                            "suggested_search_query": "",
                        }
                    )
                    + "\n```"
                }
            }

        analyzer = VLMAnalyzer(transport=fake_transport)
        result = analyzer.analyze_bytes(_make_test_image())

        self.assertIsNone(result.equipment_type)
        self.assertIsNone(result.manufacturer)
        self.assertEqual(result.confidence, "low")
        self.assertTrue(result.needs_clarification)
        self.assertGreaterEqual(len(result.clarification_questions), 1)
        self.assertGreaterEqual(len(result.uncertainties), 1)
        self.assertTrue(bool(result.suggested_search_query))

    def test_large_image_is_resized_for_vram_safety(self) -> None:
        prepared, sha256, orig_w, orig_h = validate_and_prepare_image(
            _make_test_image(width=2400, height=1600, fmt="JPEG"),
            max_side=1280,
        )
        self.assertEqual((orig_w, orig_h), (2400, 1600))
        self.assertEqual(len(sha256), 64)
        with Image.open(io.BytesIO(prepared)) as resized:
            self.assertLessEqual(max(resized.size), 1280)

    def test_invalid_images_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_and_prepare_image(b"")
        with self.assertRaises(ValueError):
            validate_and_prepare_image(b"not an image at all")
        with self.assertRaises(ValueError):
            validate_and_prepare_image(_make_test_image(width=16, height=16))
        with self.assertRaises(ValueError):
            validate_and_prepare_image(_make_test_image(), max_bytes=10)

    def test_build_rag_query_combines_question_and_visual_cues(self) -> None:
        def fake_transport(url: str, payload: dict, timeout: int) -> dict:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "equipment_type": "electric motor",
                            "manufacturer": "ABB",
                            "model_or_tag": None,
                            "visible_components": ["cooling fan cover"],
                            "visible_anomalies": ["blocked ventilation grille"],
                            "readable_text": ["ABB"],
                            "summary": "ABB motor with dust obstructing the cooling fan cover.",
                            "confidence": "medium",
                            "uncertainties": [],
                            "needs_clarification": False,
                            "clarification_questions": [],
                            "suggested_search_query": "ABB electric motor overheating blocked cooling fan",
                        }
                    )
                }
            }

        result = VLMAnalyzer(transport=fake_transport).analyze_bytes(_make_test_image())
        combined = build_rag_query_from_vision(result, "Why is the motor overheating?")
        self.assertIn("Why is the motor overheating?", combined)
        self.assertIn("ABB electric motor overheating", combined)

    def test_structured_maintenance_response_schema(self) -> None:
        resp = StructuredMaintenanceResponse(
            question="Why is this pump leaking?",
            status="success",
            route="both",
            answer="Check the mechanical shaft seal per the Grundfos CR manual [E1].",
            citations=[
                Citation(
                    id="E1",
                    type="text",
                    file_name="grundfos_cr_manual.pdf",
                    page="30",
                    score=0.91,
                )
            ],
            uncertainties=["Exact seal material variant is not visible in the photo."],
            clarification_questions=[],
            citation_validated=True,
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(len(resp.citations), 1)
        self.assertTrue(resp.safety_note)


if __name__ == "__main__":
    unittest.main()
