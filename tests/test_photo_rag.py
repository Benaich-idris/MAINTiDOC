"""Unit and API tests for MAINTiDOC Étape 2 (L2.2 / L2.6) photo-to-RAG pipeline."""

from __future__ import annotations

import asyncio
import io
import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from PIL import Image

from backend.api import agent_main
from backend.vision.photo_rag import analyze_photo_and_answer
from backend.vision.vlm_analyzer import VLMAnalyzer


def _make_photo(width: int = 320, height: int = 240, fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (width, height), color=(25, 110, 160))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestPhotoRagPipeline(unittest.TestCase):
    def test_clear_photo_runs_rag_and_returns_structured_citations(self) -> None:
        captured_queries: list[str] = []

        def fake_vlm_transport(url: str, payload: dict, timeout: int) -> dict:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "equipment_type": "centrifugal pump",
                            "manufacturer": "Grundfos",
                            "model_or_tag": None,
                            "visible_components": ["mechanical shaft seal", "motor"],
                            "visible_anomalies": ["leakage near shaft seal"],
                            "readable_text": ["GRUNDFOS"],
                            "summary": "Grundfos centrifugal pump showing leakage near the shaft seal.",
                            "confidence": "high",
                            "uncertainties": [],
                            "needs_clarification": False,
                            "clarification_questions": [],
                            "suggested_search_query": "Grundfos pump mechanical shaft seal leakage remedy",
                        }
                    )
                }
            }

        def fake_rag(query: str) -> dict:
            captured_queries.append(query)
            return {
                "route": "both",
                "answer": "Inspect and replace the shaft seal per the Grundfos CR manual [E1].",
                "citation_validated": True,
                "citation_errors": [],
                "sources": [
                    {
                        "id": "E1",
                        "type": "text",
                        "file_name": "grundfos_cr_manual.pdf",
                        "page": "30",
                        "score": 0.89,
                        "knowledge_source": "verified_troubleshooting",
                    },
                    {
                        "id": "I1",
                        "type": "image",
                        "file_name": "grundfos_cr_manual.pdf",
                        "page": "16",
                        "score": 0.77,
                        "image_path": "data/processed/pdf_images/grundfos_cr_manual/grundfos_cr_manual_p16_img1.png",
                    },
                ],
            }

        response = analyze_photo_and_answer(
            _make_photo(),
            user_question="Why is this pump leaking?",
            analyzer=VLMAnalyzer(transport=fake_vlm_transport),
            rag_fn=fake_rag,
        )

        self.assertEqual(response.status, "success")
        self.assertTrue(response.citation_validated)
        self.assertEqual(len(response.citations), 2)
        self.assertEqual(response.citations[1].image_id, "grundfos_cr_manual_p16_img1")
        self.assertEqual(response.citations[1].image_url, "/agent/images/grundfos_cr_manual_p16_img1")
        self.assertIsNotNone(response.vision_analysis)
        self.assertEqual(len(captured_queries), 1)
        self.assertIn("Grundfos pump mechanical shaft seal leakage", captured_queries[0])
        # Missing model_or_tag adds an explicit verification uncertainty
        self.assertTrue(any("model number" in u.casefold() for u in response.uncertainties))

    def test_ambiguous_photo_skips_rag_and_requests_clarification(self) -> None:
        rag_called = False

        def fake_vlm_transport(url: str, payload: dict, timeout: int) -> dict:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "equipment_type": None,
                            "manufacturer": None,
                            "model_or_tag": None,
                            "visible_components": [],
                            "visible_anomalies": [],
                            "readable_text": [],
                            "summary": "Dark, blurry close-up of a metal surface.",
                            "confidence": "low",
                            "uncertainties": ["Image is too blurry to identify equipment."],
                            "needs_clarification": True,
                            "clarification_questions": [
                                "Please share a clearer photo of the equipment nameplate."
                            ],
                            "suggested_search_query": "",
                        }
                    )
                }
            }

        def fake_rag(query: str) -> dict:
            nonlocal rag_called
            rag_called = True
            return {}

        response = analyze_photo_and_answer(
            _make_photo(),
            analyzer=VLMAnalyzer(transport=fake_vlm_transport),
            rag_fn=fake_rag,
        )

        self.assertFalse(rag_called)
        self.assertEqual(response.status, "needs_clarification")
        self.assertEqual(response.citations, [])
        self.assertGreaterEqual(len(response.clarification_questions), 1)
        self.assertGreaterEqual(len(response.uncertainties), 1)

    def test_fastapi_analyze_image_endpoint_rejects_empty_file(self) -> None:
        upload = UploadFile(filename="empty.png", file=io.BytesIO(b""))
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(agent_main.analyze_equipment_photo(file=upload, question="Check this"))
        self.assertEqual(ctx.exception.status_code, 422)

    def test_fastapi_analyze_image_endpoint_returns_structured_response(self) -> None:
        photo = _make_photo()
        upload = UploadFile(filename="pump.png", file=io.BytesIO(photo))

        def fake_vlm_transport(url: str, payload: dict, timeout: int) -> dict:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "equipment_type": "electric motor",
                            "manufacturer": "ABB",
                            "model_or_tag": "M3BP",
                            "visible_components": ["cooling fins"],
                            "visible_anomalies": ["excessive dust"],
                            "readable_text": ["ABB M3BP"],
                            "summary": "ABB M3BP motor with dust on cooling fins.",
                            "confidence": "high",
                            "uncertainties": [],
                            "needs_clarification": False,
                            "clarification_questions": [],
                            "suggested_search_query": "ABB motor overheating cooling fins maintenance",
                        }
                    )
                }
            }

        class FakeAgent:
            def ask(self, query: str) -> dict:
                return {
                    "route": "text",
                    "answer": "Clean the cooling fins and check ventilation [E1].",
                    "citation_validated": True,
                    "citation_errors": [],
                    "sources": [
                        {
                            "id": "E1",
                            "type": "text",
                            "file_name": "abb_low_voltage_motors.pdf",
                            "page": "26",
                            "score": 0.88,
                        }
                    ],
                }

        with (
            patch.object(agent_main, "get_vlm_analyzer", return_value=VLMAnalyzer(transport=fake_vlm_transport)),
            patch.object(agent_main, "get_agent", return_value=FakeAgent()),
        ):
            result = asyncio.run(
                agent_main.analyze_equipment_photo(
                    file=upload,
                    question="Why is this motor running hot?",
                    document_id=None,
                )
            )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.vision_analysis.manufacturer, "ABB")
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].file_name, "abb_low_voltage_motors.pdf")


if __name__ == "__main__":
    unittest.main()
