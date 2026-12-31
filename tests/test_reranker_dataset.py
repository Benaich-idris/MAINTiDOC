"""Unit tests for MAINTiDOC Étape 2 (L2.3) reranker dataset builder."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_reranker_dataset as brd


def _fake_passage(
    doc_idx: int,
    page: int,
    family: str,
    text: str,
) -> dict:
    doc_hash = brd.stable_digest([f"doc_{doc_idx}"])
    return {
        "source_id": f"M{doc_idx:02d}",
        "document_id": f"manual_{doc_idx}",
        "document_sha256": doc_hash,
        "manufacturer": "ABB" if family == "motors" else "Grundfos",
        "equipment_family": family,
        "source_path": f"data/raw/{family}/manual_{doc_idx}.pdf",
        "chunk_id": f"FT:{doc_hash}:p{page}:c1",
        "page_number": page,
        "text": text,
        "candidate_for_generation": True,
        "duplicate_of": None,
    }


class TestRerankerDatasetBuilder(unittest.TestCase):
    def test_document_splits_have_zero_overlap(self) -> None:
        docs = {}
        for i in range(15):
            for fam in ("motors", "pumps"):
                h = brd.stable_digest([fam, str(i)])
                docs[h] = {"source_id": f"{fam}_{i}", "equipment_family": fam}
        splits = brd.make_document_splits(docs)
        self.assertEqual(set(splits.values()), {"train", "dev", "test"})
        self.assertEqual(len(splits), 30)

    def test_generation_and_hard_negative_isolation(self) -> None:
        p1 = _fake_passage(
            1,
            10,
            "motors",
            "Before commissioning the ABB motor, measure the insulation resistance with a 500 V megohmmeter. "
            "The minimum acceptable insulation resistance at 25 °C is 100 MΩ for new windings. "
            "Ensure the motor shaft rotates freely by hand and verify the cooling fan clearance before energizing.",
        )
        p2 = _fake_passage(
            1,
            11,
            "motors",
            "Adjacent page 11 should never be picked as a negative for page 10. "
            "Verify bearing lubrication intervals and motor mounting bolt torque before startup. "
            "Check electrical grounding connections on the terminal box frame.",
        )
        p3 = _fake_passage(
            1,
            25,
            "motors",
            "When replacing rolling bearings on ABB low-voltage motors, heat the inner ring evenly to 110 °C. "
            "Do not exceed 120 °C during bearing mounting to avoid metallurgical damage to the steel races. "
            "Inspect the shaft journal for scoring or fretting corrosion prior to installation.",
        )
        p4 = _fake_passage(
            2,
            18,
            "motors",
            "Excessive vibration in an electric motor is frequently caused by shaft misalignment or an unbalanced coupling. "
            "Use a laser alignment tool to align the motor shaft within 0.05 mm parallel offset. "
            "Inspect the foundation bolts and check for soft foot conditions.",
        )

        def fake_transport(url: str, model: str, payload: dict, timeout: int) -> dict:
            return {
                "items": [
                    {
                        "anchor_id": 1,
                        "language": "en",
                        "question": "What is the minimum insulation resistance required for ABB motor windings at 25 °C?",
                    },
                    {
                        "anchor_id": 1,
                        "language": "fr",
                        "question": "Quelle est la résistance d'isolement minimale requise pour les bobinages d'un moteur ABB à 25 °C ?",
                    },
                ]
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            processed: set[str] = set()
            seen_q: set[str] = set()
            created, stats = brd.generate_examples_for_split(
                split_name="train",
                split_passages=[p1, p2, p3, p4],
                passage_limit=1,
                num_negatives=2,
                output_dir=out_dir,
                processed_chunks=processed,
                seen_queries=seen_q,
                model="llama3.2:3b",
                ollama_url="http://127.0.0.1:11434",
                timeout=30,
                transport=fake_transport,
            )

            self.assertEqual(created, 2)
            self.assertEqual(stats["created_en"], 1)
            self.assertEqual(stats["created_fr"], 1)

            rows = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["split"], "train")
                self.assertIn(row["answer_quote"], row["positive"]["text"])
                neg_pages = [
                    (n["document_sha256"], n["page_number"])
                    for n in row["hard_negatives"]
                ]
                # Adjacent page 11 in doc 1 must never appear as negative for page 10
                if row["positive"]["document_sha256"] == p1["document_sha256"] and row["positive"]["page_number"] == 10:
                    self.assertNotIn((p1["document_sha256"], 11), neg_pages)


if __name__ == "__main__":
    unittest.main()
