# MAINTiDOC — Technical architecture

## Current demonstrated flow

```mermaid
flowchart TD
    U[Technician / Streamlit] --> API[FastAPI]
    API --> M{Knowledge mode}
    M -->|Manufacturer KB| A[LangGraph maintenance agent]
    M -->|Uploaded PDF| B[Upload + document-scoped agent]
    B --> T[BGE-M3 text embeddings]
    B --> I[CLIP image embeddings]
    T --> PG[(PostgreSQL + pgvector)]
    I --> PG
    A --> Q[(Existing manufacturer indexes / curated records)]
    A --> PG
    B --> PG
    A --> L[Local Ollama Qwen2.5]
    B --> L
    L --> V[Citation-ID and evidence checks]
    V --> API
    API --> U
```

Uploaded PDFs receive a content-derived SHA-256 `document_id`; the text index stores `upload_document_id` in metadata, while image rows are filtered by their own `document_id`. Filtering happens in SQL before retrieving the selected document's evidence. The manufacturer KB is a separate route and its image source isolation is still under investigation (K03).

## Ingestion

1. Accept a PDF with size, page-count and PDF-parse validation.
2. Store a local copy and metadata in a hash-derived directory.
3. Extract PDF text via LlamaIndex; split to BGE-M3 chunks and index in PGVector.
4. Extract supported embedded raster images via PyMuPDF; encode with CLIP; optionally describe with Qwen2.5-VL; store file path, page and embeddings.
5. Mark metadata as indexed or failed; retries must be idempotent and document-specific.

The system does **not** yet guarantee OCR for scans, extraction of vector-only diagrams, table structure preservation, or cross-manual permissions.

## Retrieval and answering

- The uploaded agent routes requests to `text`, `image` or `both`.
- It retrieves only chunks tagged with the selected document identifier.
- It generates a source-grounded response with reference IDs and PDF-page references, then applies citation/evidence checks and may abstain.
- The frontend renders actual indexed images, not merely their AI-generated descriptions.
- Local Ollama inference may abort on token repetition; the latest agent includes bounded inference/retry handling, validated only on limited cases.

## Deployment and trust boundaries

- Local-only prototype: `127.0.0.1:8000` FastAPI and `localhost:8501` Streamlit.
- PostgreSQL and Qdrant run in Docker locally; Ollama runs locally.
- Model-generated content, PDF text and image descriptions are untrusted inputs; reference integrity is not equivalent to claim correctness.
- Authentication, authorization, per-user file access, audit logging, public deployment controls, and safe MCP approval workflows are **future work**.

## Future target from the assignment brief

The original academic brief also specifies a server-side MCP workflow for `get_equipment_history`, `get_open_tickets`, and human-approved `create_ticket`, along with access control, an adapted multilingual reranker, structured experiment tracking and adversarial security evaluation. Those are **not represented as completed components** in this diagram.
