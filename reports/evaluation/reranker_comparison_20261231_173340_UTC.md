# MAINTiDOC — Étape 2 (L2.5) Reranker Comparative Evaluation

- **Generated (UTC):** `2026-12-31T17:33:40.143308+00:00`
- **Held-out test queries:** 122 (pool size: 520 passages, top-20 reranked)
- **Bi-encoder:** `BAAI/bge-m3`
- **Base reranker:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- **Adapted reranker:** `C:\Users\HP\Documents\MAINTiDOC\models\reranker\maintidoc-reranker-v1`

> **Note:** All metrics below are observed experimental results on held-out manuals (zero document overlap with training), not production guarantees.

## Overall Results

| Configuration | nDCG@5 | MRR@10 | Recall@5 | Recall@10 | Elapsed (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1. No reranker (BGE-M3 dense) | 0.6224 | 0.6057 | 0.7049 | 0.7869 | 85.81 |
| 2. Initial base reranker | 0.6942 | 0.6707 | 0.7787 | 0.8197 | 37.33 |
| 3. Adapted MAINTiDOC reranker | 0.7316 | 0.7102 | 0.8033 | 0.8279 | 36.17 |

## Breakdown by Language

| Configuration | Language | Count | nDCG@5 | MRR@10 |
| :--- | :--- | ---: | ---: | ---: |
| `no_reranker` | `en` | 61 | 0.6645 | 0.6406 |
| `no_reranker` | `fr` | 61 | 0.5804 | 0.5707 |
| `base_reranker` | `en` | 61 | 0.7384 | 0.7209 |
| `base_reranker` | `fr` | 61 | 0.6499 | 0.6204 |
| `adapted_reranker` | `en` | 61 | 0.7822 | 0.7655 |
| `adapted_reranker` | `fr` | 61 | 0.6810 | 0.6548 |
