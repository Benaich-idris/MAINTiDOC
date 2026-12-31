"""Unit tests for MAINTiDOC Étape 2 (L2.4 / L2.5) reranker training & evaluation."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_reranker as ev
import train_reranker as tr


class TestRerankerPipeline(unittest.TestCase):
    def test_ndcg_at_5_and_mrr_at_10_exact_values(self) -> None:
        ranked = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11"]
        self.assertAlmostEqual(ev.ndcg_at_k(ranked, "c1", k=5), 1.0)
        self.assertAlmostEqual(ev.ndcg_at_k(ranked, "c2", k=5), 1.0 / math.log2(3))
        self.assertAlmostEqual(ev.ndcg_at_k(ranked, "c5", k=5), 1.0 / math.log2(6))
        self.assertEqual(ev.ndcg_at_k(ranked, "c6", k=5), 0.0)

        self.assertAlmostEqual(ev.mrr_at_k(ranked, "c1", k=10), 1.0)
        self.assertAlmostEqual(ev.mrr_at_k(ranked, "c4", k=10), 0.25)
        self.assertAlmostEqual(ev.mrr_at_k(ranked, "c10", k=10), 0.1)
        self.assertEqual(ev.mrr_at_k(ranked, "c11", k=10), 0.0)

    def test_verify_no_document_leakage_catches_overlap(self) -> None:
        row_a = {"positive": {"document_sha256": "aaa"}, "hard_negatives": [{"document_sha256": "bbb"}]}
        row_b = {"positive": {"document_sha256": "ccc"}, "hard_negatives": [{"document_sha256": "ddd"}]}
        row_c = {"positive": {"document_sha256": "eee"}, "hard_negatives": [{"document_sha256": "fff"}]}
        tr.verify_no_document_leakage([row_a], [row_b], [row_c])

        leaky = {"positive": {"document_sha256": "aaa"}, "hard_negatives": []}
        with self.assertRaises(ValueError):
            tr.verify_no_document_leakage([row_a], [leaky], [row_c])

    def test_build_training_pairs_balances_pos_and_neg(self) -> None:
        rows = [
            {
                "query": "How to check bearing lubrication?",
                "positive": {"text": "Positive passage."},
                "hard_negatives": [{"text": "Neg 1"}, {"text": "Neg 2"}, {"text": "Neg 3"}],
            }
        ]
        pairs = tr.build_training_pairs(rows, max_negatives_per_query=2, seed=42)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(sum(1 for _, _, y in pairs if y == 1.0), 1)
        self.assertEqual(sum(1 for _, _, y in pairs if y == 0.0), 2)

    def test_summarize_metrics_groups_by_language_and_family(self) -> None:
        summary = ev.summarize_metrics(
            [
                {"example_id": "1", "language": "en", "equipment_family": "motors", "rank": 1, "ndcg_at_5": 1.0, "mrr_at_10": 1.0},
                {"example_id": "2", "language": "fr", "equipment_family": "pumps", "rank": 2, "ndcg_at_5": 0.6309, "mrr_at_10": 0.5},
            ]
        )
        self.assertEqual(summary["overall"]["count"], 2)
        self.assertAlmostEqual(summary["overall"]["mrr_at_10"], 0.75)
        self.assertIn("en", summary["by_language"])
        self.assertIn("fr", summary["by_language"])
        self.assertIn("motors", summary["by_family"])
        self.assertIn("pumps", summary["by_family"])


if __name__ == "__main__":
    unittest.main()
