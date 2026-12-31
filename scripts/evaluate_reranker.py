"""MAINTiDOC Étape 2 (L2.5) — Comparative reranker benchmark (nDCG@5, MRR@10).

Evaluates three retrieval configurations on the held-out ``test.jsonl`` split
(unseen manuals, zero document leakage):
1. ``no_reranker``: Dense bi-encoder retrieval (``BAAI/bge-m3``) over the full
   held-out test passage pool (top-K candidates).
2. ``base_reranker``: Initial pre-trained multilingual cross-encoder reranking
   the top-K dense candidates.
3. ``adapted_reranker``: Fine-tuned versioned MAINTiDOC reranker from L2.4
   reranking the exact same top-K dense candidates.

Writes JSON and Markdown comparison reports to ``reports/evaluation/``.

Example:
    poetry run python scripts/evaluate_reranker.py ^
        --adapted-model models/reranker/maintidoc-reranker-v1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

DEFAULT_DATASET_DIR = Path("data/annotations/finetuning/reranker_dataset_v1")
DEFAULT_CORPUS_BASE = Path("data/annotations/finetuning")
DEFAULT_BIENCODER = "BAAI/bge-m3"
DEFAULT_BASE_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_REPORT_DIR = Path("reports/evaluation")


def ndcg_at_k(ranked_ids: list[str], relevant_id: str, k: int = 5) -> float:
    """Binary nDCG@k for single-relevant-passage retrieval."""
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id == relevant_id:
            return 1.0 / math.log2(idx + 1)
    return 0.0


def mrr_at_k(ranked_ids: list[str], relevant_id: str, k: int = 10) -> float:
    """Reciprocal rank at cutoff k."""
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id == relevant_id:
            return 1.0 / idx
    return 0.0


def summarize_metrics(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    if not per_query:
        return {"count": 0, "ndcg_at_5": 0.0, "mrr_at_10": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0}

    def avg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        return {
            "count": n,
            "ndcg_at_5": round(sum(x["ndcg_at_5"] for x in items) / n, 4),
            "mrr_at_10": round(sum(x["mrr_at_10"] for x in items) / n, 4),
            "recall_at_5": round(sum(1.0 for x in items if x["rank"] is not None and x["rank"] <= 5) / n, 4),
            "recall_at_10": round(sum(1.0 for x in items if x["rank"] is not None and x["rank"] <= 10) / n, 4),
        }

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in per_query:
        by_lang[item["language"]].append(item)
        by_family[item["equipment_family"]].append(item)

    return {
        "overall": avg(per_query),
        "by_language": {k: avg(v) for k, v in sorted(by_lang.items())},
        "by_family": {k: avg(v) for k, v in sorted(by_family.items())},
    }


def load_test_pool(
    dataset_dir: Path,
    test_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the candidate pool of all passages belonging to the held-out test documents."""
    test_doc_hashes = {r["positive"]["document_sha256"] for r in test_rows}
    by_chunk: dict[str, dict[str, Any]] = {}

    # Seed with all positives and hard negatives from test_rows first
    for row in test_rows:
        pos = row["positive"]
        by_chunk[pos["chunk_id"]] = {"chunk_id": pos["chunk_id"], "text": pos["text"]}
        for neg in row.get("hard_negatives", []):
            by_chunk[neg["chunk_id"]] = {"chunk_id": neg["chunk_id"], "text": neg["text"]}

    # Enrich with all remaining passages from the same held-out test manuals
    report_path = dataset_dir / "dataset_report.json"
    if report_path.is_file():
        corpus_path = Path(json.loads(report_path.read_text(encoding="utf-8")).get("corpus", ""))
        passages_path = corpus_path / "passages.jsonl"
        if passages_path.is_file():
            with passages_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    p = json.loads(line)
                    if p.get("document_sha256") in test_doc_hashes and p.get("candidate_for_generation") and not p.get("duplicate_of"):
                        cid = p["chunk_id"]
                        if cid not in by_chunk:
                            by_chunk[cid] = {"chunk_id": cid, "text": " ".join(p["text"].split())}

    return list(by_chunk.values())


def retrieve_dense_candidates(
    biencoder_name: str,
    test_rows: list[dict[str, Any]],
    pool: list[dict[str, Any]],
    top_k: int,
    device: str,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    model = SentenceTransformer(biencoder_name, device=device)
    pool_texts = [p["text"] for p in pool]
    query_texts = [r["query"] for r in test_rows]

    pool_emb = model.encode(
        pool_texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    query_emb = model.encode(
        query_texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    scores_matrix = np.matmul(query_emb, pool_emb.T)

    candidates_per_query: list[list[dict[str, Any]]] = []
    per_query_metrics: list[dict[str, Any]] = []
    for qi, row in enumerate(test_rows):
        sims = scores_matrix[qi]
        top_indices = np.argsort(-sims)[:top_k]
        cands = [
            {
                "chunk_id": pool[int(idx)]["chunk_id"],
                "text": pool[int(idx)]["text"],
                "dense_score": float(sims[int(idx)]),
            }
            for idx in top_indices
        ]
        candidates_per_query.append(cands)
        ranked_ids = [c["chunk_id"] for c in cands]
        target = row["positive"]["chunk_id"]
        rank = ranked_ids.index(target) + 1 if target in ranked_ids else None
        per_query_metrics.append(
            {
                "example_id": row["example_id"],
                "language": row["language"],
                "equipment_family": row["positive"]["equipment_family"],
                "rank": rank,
                "ndcg_at_5": ndcg_at_k(ranked_ids, target, k=5),
                "mrr_at_10": mrr_at_k(ranked_ids, target, k=10),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    del model, pool_emb, query_emb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return candidates_per_query, per_query_metrics, elapsed


def evaluate_cross_encoder(
    model_name_or_path: str,
    test_rows: list[dict[str, Any]],
    candidates_per_query: list[list[dict[str, Any]]],
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    reranker = CrossEncoder(model_name_or_path, max_length=max_length, device=device)
    per_query_metrics: list[dict[str, Any]] = []

    for row, cands in zip(test_rows, candidates_per_query):
        pairs = [(row["query"], c["text"]) for c in cands]
        scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        order = sorted(range(len(cands)), key=lambda i: float(scores[i]), reverse=True)
        ranked_ids = [cands[i]["chunk_id"] for i in order]
        target = row["positive"]["chunk_id"]
        rank = ranked_ids.index(target) + 1 if target in ranked_ids else None
        per_query_metrics.append(
            {
                "example_id": row["example_id"],
                "language": row["language"],
                "equipment_family": row["positive"]["equipment_family"],
                "rank": rank,
                "ndcg_at_5": ndcg_at_k(ranked_ids, target, k=5),
                "mrr_at_10": mrr_at_k(ranked_ids, target, k=10),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    del reranker
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return per_query_metrics, elapsed


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# MAINTiDOC — Étape 2 (L2.5) Reranker Comparative Evaluation",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Held-out test queries:** {report['test_queries']} (pool size: {report['candidate_pool_size']} passages, top-{report['top_k_candidates']} reranked)",
        f"- **Bi-encoder:** `{report['models']['biencoder']}`",
        f"- **Base reranker:** `{report['models']['base_reranker']}`",
        f"- **Adapted reranker:** `{report['models']['adapted_reranker']}`",
        "",
        "> **Note:** All metrics below are observed experimental results on held-out manuals (zero document overlap with training), not production guarantees.",
        "",
        "## Overall Results",
        "",
        "| Configuration | nDCG@5 | MRR@10 | Recall@5 | Recall@10 | Elapsed (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("no_reranker", "1. No reranker (BGE-M3 dense)"),
        ("base_reranker", "2. Initial base reranker"),
        ("adapted_reranker", "3. Adapted MAINTiDOC reranker"),
    ):
        ov = report["results"][key]["overall"]
        sec = report["timings_seconds"][key]
        lines.append(
            f"| {label} | {ov['ndcg_at_5']:.4f} | {ov['mrr_at_10']:.4f} | "
            f"{ov['recall_at_5']:.4f} | {ov['recall_at_10']:.4f} | {sec:.2f} |"
        )

    lines.extend(["", "## Breakdown by Language", ""])
    lines.append("| Configuration | Language | Count | nDCG@5 | MRR@10 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    for key in ("no_reranker", "base_reranker", "adapted_reranker"):
        for lang, metrics in report["results"][key]["by_language"].items():
            lines.append(
                f"| `{key}` | `{lang}` | {metrics['count']} | {metrics['ndcg_at_5']:.4f} | {metrics['mrr_at_10']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--biencoder", default=DEFAULT_BIENCODER)
    parser.add_argument("--base-reranker", default=DEFAULT_BASE_RERANKER)
    parser.add_argument("--adapted-model", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()

    root = args.root.resolve()
    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (root / args.dataset_dir)
    adapted_path = args.adapted_model if args.adapted_model.is_absolute() else (root / args.adapted_model)
    report_dir = args.report_dir if args.report_dir.is_absolute() else (root / args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    test_path = dataset_dir / "test.jsonl"
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing test split: {test_path}")
    test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = load_test_pool(dataset_dir, test_rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"MAINTiDOC L2.5 — Evaluating {len(test_rows)} held-out queries over {len(pool)} passages on {device}",
        flush=True,
    )
    candidates, dense_metrics, t_dense = retrieve_dense_candidates(
        args.biencoder, test_rows, pool, args.top_k, device
    )
    base_metrics, t_base = evaluate_cross_encoder(
        args.base_reranker, test_rows, candidates, device, batch_size=args.batch_size
    )
    adapted_metrics, t_adapted = evaluate_cross_encoder(
        str(adapted_path), test_rows, candidates, device, batch_size=args.batch_size
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "test_queries": len(test_rows),
        "candidate_pool_size": len(pool),
        "top_k_candidates": args.top_k,
        "device": device,
        "models": {
            "biencoder": args.biencoder,
            "base_reranker": args.base_reranker,
            "adapted_reranker": str(adapted_path),
        },
        "timings_seconds": {
            "no_reranker": t_dense,
            "base_reranker": t_base,
            "adapted_reranker": t_adapted,
        },
        "results": {
            "no_reranker": summarize_metrics(dense_metrics),
            "base_reranker": summarize_metrics(base_metrics),
            "adapted_reranker": summarize_metrics(adapted_metrics),
        },
    }

    json_out = report_dir / f"reranker_comparison_{stamp}.json"
    md_out = report_dir / f"reranker_comparison_{stamp}.md"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"Saved JSON report: {json_out}")
    print(f"Saved Markdown report: {md_out}")


if __name__ == "__main__":
    main()
