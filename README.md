# MAINTiDOC

**Multimodal, document-grounded maintenance assistant (academic prototype)**

MAINTiDOC helps technicians search industrial maintenance manuals, retrieve technical diagrams, and draft answers with references to the underlying PDF pages. It is a **documentary aid**, not an autonomous diagnostic system or an equipment controller. Technicians must verify safety-critical steps against the actual manufacturer documentation.

## Demonstrated functionality

- Manufacturer knowledge-base mode with retrieved text, diagrams, and a small set of human-approved troubleshooting records.
- Uploaded-PDF mode: validate and save a PDF, index document text with BGE-M3 and extracted images with CLIP, and ask questions scoped to its SHA-256 document identifier.
- PostgreSQL with pgvector for dynamic text/image retrieval; an earlier manufacturer-knowledge workflow also uses Qdrant.
- LangGraph routing between text, image, and combined retrieval; Ollama/Qwen2.5 for answer generation and Qwen2.5-VL for image description.
- FastAPI API and Streamlit frontend with image previews and cited source pages.
- Citation-identifier checks, document-scoped retrieval for uploaded PDFs, and explicit abstention for some unsupported requests.
- Seven-case automated API/retrieval evaluation suite.

**Not demonstrated as complete:** authenticated multi-user access control; image-grounded user-photo interpretation as an end-to-end user workflow; MCP maintenance-history/ticket approval; fine-tuned reranker comparison; MLflow and comprehensive CI/security testing. These are requirements in the larger assignment, not validated features of this prototype.

## Stack

Python 3.13 · Poetry · FastAPI · Streamlit · LangGraph/LangChain · LlamaIndex · PostgreSQL 17 + pgvector · Qdrant · BGE-M3 · CLIP · local Ollama models (`qwen2.5:7b`, `qwen2.5vl:3b`) · PyMuPDF · Docker Compose.

Development testing used Windows PowerShell and an NVIDIA GeForce GTX 1650 Ti (4 GB VRAM). CUDA acceleration is helpful but performance varies with hardware and software configuration.

## Repository layout (principal components)

```text
backend/
  api/
    main.py
    agent_main.py
    upload_main.py
    index_main.py
    document_ask_main.py
  agents/
    maintenance_agent.py
    uploaded_document_agent.py
  ingestion/
    dynamic_multimodal_indexer.py
  retrieval/
    ...
frontend/
  agent_app.py
evaluation/
  evaluate_maintidoc.py
docs/
  ARCHITECTURE.md
  EVALUATION.md
  LIMITATIONS.md
  HUMAN_REVIEW_GUIDE.md
poetry.lock
pyproject.toml
docker-compose.yml
```

The file list describes the working development structure; verify paths against the final repository before release.

## Local setup (Windows / PowerShell)

1. Install **Python 3.13, Poetry, Docker Desktop and Ollama**. Ensure Docker and Ollama services are running.
2. From the project root, install frozen project dependencies:

   ```powershell
   poetry install
   ```

3. Start project services (see `docker-compose.yml` for actual service configuration):

   ```powershell
   docker compose up -d
   docker ps
   ```

4. Ensure required models are present:

   ```powershell
   ollama list
   # If absent, fetch the models:
   ollama pull qwen2.5:7b
   ollama pull qwen2.5vl:3b
   ```

5. Configure the **local PostgreSQL settings** to match the Docker Compose configuration. Do not commit real passwords. Example names recognized in the development code:

   ```powershell
   $env:MAINTIDOC_PG_HOST = "127.0.0.1"
   $env:MAINTIDOC_PG_PORT = "5433"
   $env:MAINTIDOC_PG_DB = "maintidoc"
   $env:MAINTIDOC_PG_USER = "maintidoc"
   $env:MAINTIDOC_PG_PASSWORD = "<your-local-password>"
   ```

6. Start the full API entry point and Streamlit in **separate terminals**:

   ```powershell
   poetry run uvicorn backend.api.document_ask_main:app --host 127.0.0.1 --port 8000
   ```

   ```powershell
   poetry run streamlit run frontend/agent_app.py
   ```

7. Open `http://127.0.0.1:8501`; API reference: `http://127.0.0.1:8000/docs`.

**Reproducibility note:** PDF manuals, extracted images, human-reviewed annotation files and vector database volumes may be intentionally excluded from Git for copyright, privacy or size reasons. After cloning, restore only legally shareable approved documents and re-run the project's ingestion/indexing steps; an empty database will not answer pre-indexed manufacturer questions. The uploaded-PDF workflow can index new text-based manuals directly. Do not expose the local application to the public internet without authentication and authorization.

## API examples

- `GET /health` and `GET /agent/health`
- `POST /agent/ask` — original manufacturer knowledge-base agent
- `POST /documents/upload` — upload, validate, and identify PDF
- `GET /documents/{document_id}` — saved document metadata
- `POST /documents/{document_id}/index` — index uploaded text and embedded images
- `POST /documents/{document_id}/ask` — ask only about the selected document
- `GET /agent/images/{image_id}` — locally serve an indexed image

Example uploaded-document request:

```json
{"question": "What are the motor cooling requirements for this pump?"}
```

Use the SHA-256 `document_id` returned by upload in the URL. The same PDF bytes get the same ID.

## Evaluation

```powershell
poetry run python evaluation/evaluate_maintidoc.py --suite smoke
poetry run python evaluation/evaluate_maintidoc.py --suite full
```

**Latest observed full run: 27 November 2026:** seven HTTP-successful requests, **six of seven automated contracts passed**, one `K03` image source-file isolation warning (`source_isolation_failed:I1`); uploaded-document isolation checks passed **4/4**. This is not a 100% answer-accuracy or safety result. Read [Evaluation](docs/EVALUATION.md) and [Limitations](docs/LIMITATIONS.md).

## Safety and scope

- Treat responses and visual descriptions as unverified unless independently checked against the cited PDF evidence.
- De-energize and isolate machinery and follow qualified-personnel and manufacturer-specific safety procedures.
- No production equipment actuation, autonomous tickets, or guaranteed diagnosis.
- Do not upload confidential, personal or copyrighted documents without appropriate permission.

## Assignment status

This repository demonstrates the **multimodal RAG/agent prototype subset** of the academic MAINTiDOC brief. The brief additionally specifies MCP tools, human-approved tickets, fine-tuning experiments, security tests and MLOps; the [Limitations](docs/LIMITATIONS.md) file records these gaps rather than claiming full assignment completion.
