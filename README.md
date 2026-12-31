# MAINTiDOC

**Multimodal, document-grounded maintenance assistant (academic prototype)**

MAINTiDOC helps technicians search industrial maintenance manuals, retrieve technical diagrams, and draft answers with references to the underlying PDF pages. It is a **documentary aid**, not an autonomous diagnostic system or an equipment controller. Technicians must verify safety-critical steps against the actual manufacturer documentation.

## Delivered Capabilities (V1 → V4)

- **V1 — Documentary RAG & Isolation:** Manufacturer KB (Grundfos, ABB, WEG) + Uploaded-PDF mode with SHA-256 document isolation, BGE-M3 embeddings in PostgreSQL+pgvector / Qdrant, FastAPI & Streamlit UI, citation-ID validation, and explicit abstention.
- **V2 — Multimodal VLM & Adapted Reranker:**
  - Open-weights VLM photo analyzer (`qwen2.5vl:3b` via Ollama, [vlm_analyzer.py](backend/vision/vlm_analyzer.py)) + photo-to-RAG orchestration ([photo_rag.py](backend/vision/photo_rag.py)) + `POST /agent/analyze-image` + Streamlit photo upload with structured Pydantic outputs (`citations`, `uncertainties`, `clarification_questions`).
  - Bilingual EN/FR document-split reranker dataset (943 queries / 2,829 contrastive triplets across 30 manuals) and fine-tuned compact multilingual cross-encoder (`maintidoc-reranker-v1`).
  - **Observed held-out benchmark (122 unseen queries, 4 unseen manuals):** `nDCG@5` improved from `0.6224` (no reranker) → `0.6942` (base) → **`0.7316`** (adapted), and `MRR@10` from `0.6057` → `0.6707` → **`0.7102`** ([report](reports/evaluation/reranker_comparison_20261231_173340_UTC.md)).
- **V3 — Agentic LangGraph & MCP Maintenance Service:**
  - Standard JSON-RPC 2.0 MCP server ([maintenance_server.py](backend/mcp/maintenance_server.py)) & client ([client.py](backend/mcp/client.py)) exposing `get_equipment_history`, `get_open_tickets`, and `create_ticket`.
  - Documented LangGraph `StateGraph` ([LANGGRAPH_WORKFLOW.md](docs/LANGGRAPH_WORKFLOW.md)) with `interrupt_before=["execute_create_ticket"]`, server-side RBAC, content+user-bound HMAC-SHA256 approval tokens, and SQLite idempotency.
- **V4 — Telegram Bot, Security & Unified Deployment:**
  - Operational Telegram bot ([telegram_bot.py](bot/telegram_bot.py)) supporting `/start`, `/ask`, `/analyze`, `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel` with server-side `X-Telegram-User-Id` identity mapping, rate limiting, prompt-injection blocking, and minimal audit logging.
  - Unified [docker-compose.yml](docker-compose.yml) (Qdrant, PostgreSQL+pgvector, MinIO, MLflow, FastAPI, Streamlit, Telegram Bot), [Dockerfile](Dockerfile), [.env.example](.env.example), [DEPLOYMENT.md](docs/DEPLOYMENT.md), and [DEMO_GUIDE.md](docs/DEMO_GUIDE.md).
  - Automated test suite (**30/30 unit & integration tests passing**) + **150-scenario evaluation & security benchmark** (**150/150 passing**, [report](reports/evaluation/v4_150_scenarios_20261231_181535_UTC.md)).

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
  screenshots/
ARCHITECTURE.md
LIMITATIONS.md
GITHUB_DELIVERY.md
poetry.lock
pyproject.toml
docker-compose.yml
```

The file list describes the working development structure; verify paths against the final repository before release.

## Livrables et démonstration (captures d’écran)

Les captures suivantes proviennent de l’interface Streamlit de MAINTiDOC. Elles illustrent les fonctionnalités livrées et les questions utilisées pendant les démonstrations. Les références et scores montrés correspondent à ces exécutions ; les résultats génératifs peuvent varier d’un lancement à l’autre.

### 1. Diagnostic de panne — Pompe Grundfos CR

**Mode :** `Manufacturer knowledge base`  
**Question :** *What are the possible causes and remedies when a Grundfos CR pump does not run?*

Le système affiche plusieurs causes possibles du non-démarrage d’une pompe, des actions correctives et des références au manuel constructeur Grundfos CR (page 30). Le panneau *Evidence & references* permet de consulter les sources associées.

![Diagnostic de panne Grundfos CR et références documentaires](docs/screenshots/01_manufacturer_troubleshooting.png)

### 2. Diagnostic de vibrations — Moteur ABB

**Mode :** `Manufacturer knowledge base`  
**Question :** *What causes excessive vibration in an ABB electric motor?*

L’agent propose des causes et actions correctives possibles, en citant les extraits du manuel des moteurs ABB (page 26). Cette capture illustre l’interrogation d’un second constructeur.

![Diagnostic de vibrations d’un moteur ABB](docs/screenshots/02_abb_motor_troubleshooting.png)

### 3. Recherche de schémas techniques — Base constructeur

**Mode :** `Manufacturer knowledge base`  
**Question :** *Show me a diagram of a Grundfos pump installation.*

Le module de recherche visuelle retrouve des figures d’installation depuis les documents constructeurs, avec indication des pages et des scores de similarité CLIP. Les résultats affichés proviennent du corpus constructeur filtré.

![Schémas d’installation de pompes Grundfos et scores CLIP](docs/screenshots/03_manufacturer_diagrams.png)

### 4. Importation et indexation dynamique des PDF

**Mode :** `Uploaded PDF`  
**Action :** ajouter le manuel `grundfos_cre_manual.pdf` à la bibliothèque et sélectionner le document actif.

La barre latérale présente l’interface d’importation, le document sélectionné, son nombre de pages (74) et son statut **Ready for questions**. Le document est identifié par son empreinte SHA-256, et ses contenus texte et images sont indexés pour la recherche.

![Bibliothèque des PDF et statut du document indexé](docs/screenshots/04_pdf_upload_indexing.png)

### 5. Recherche multimodale dans un PDF importé

**Mode :** `Uploaded PDF`  
**Document actif :** `grundfos_cre_manual.pdf`  
**Question :** *Show me a technical diagram from this manual.*

L’assistant affiche des images extraites du manuel sélectionné, avec pages PDF et scores de similarité CLIP. Ce scénario démontre la recherche image à partir d’une question en langage naturel.

![Recherche de diagrammes dans le manuel Grundfos CRE importé](docs/screenshots/05_uploaded_pdf_diagrams.png)

### 6. Isolation documentaire — Question hors du PDF sélectionné

**Mode :** `Uploaded PDF`  
**Document actif :** `grundfos_cre_manual.pdf`  
**Question :** *What causes excessive vibration in an ABB electric motor?*

Comme le document actif concerne Grundfos CRE et non ABB, l’agent indique que la question est hors du périmètre du manuel sélectionné, plutôt que d’utiliser un autre document. Ce comportement illustre le mécanisme d’isolation documentaire.

![Refus d’une question ABB en mode PDF Grundfos CRE](docs/screenshots/06_document_isolation.png)

> **Note de sécurité :** les citations et les contrôles automatiques ne remplacent pas la vérification des procédures de maintenance dans les manuels officiels par un personnel qualifié.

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

7. Open `http://localhost:8501`; API reference: `http://127.0.0.1:8000/docs`.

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

**Dernière évaluation complète — 27 novembre 2026 (run `20261127_230617_UTC`) :** **7/7 tests de contrat réussis**, **7/7 requêtes HTTP réussies**, **4/4 contrôles d’isolation des PDF importés réussis**. Le scénario K03 relatif aux images constructeur a réussi après correction du filtrage. Le scénario U01 indique toutefois `missing_expected_concept:cooling_clearance`, ce qui signale une réponse potentiellement incomplète malgré le succès du test de contrat. Ces métriques ne prouvent pas l’exactitude complète des réponses ni la sécurité industrielle. Les rapports détaillés figurent dans `reports/evaluation/`. Consulter également [Limitations](LIMITATIONS.md).

## Safety and scope

- Treat responses and visual descriptions as unverified unless independently checked against the cited PDF evidence.
- De-energize and isolate machinery and follow qualified-personnel and manufacturer-specific safety procedures.
- No production equipment actuation, autonomous tickets, or guaranteed diagnosis.
- Do not upload confidential, personal or copyrighted documents without appropriate permission.

## Assignment status

All four stages of the MAINTiDOC roadmap (V1–V4) are implemented and verified with automated tests and evaluation reports. Observed metrics remain experimental results on local hardware, not industrial safety guarantees; see [LIMITATIONS.md](LIMITATIONS.md) for documented constraints.
