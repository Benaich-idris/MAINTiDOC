# Step 83 — GitHub delivery gate

This is a **local-only prototype checkpoint**, not a declaration of full assignment completion.

## 1. Preserve reproducibility and review files

Copy the supplied README to the project root, and the `docs/` and `evaluation/human_review_template.csv` materials into the corresponding project directories. Keep the project's **existing** `evaluation/evaluate_maintidoc.py` unchanged.

Include the updated `frontend/agent_app.py`, `backend/agents/uploaded_document_agent.py`, and current API/indexing code already tested on the local computer.

## 2. Check `.gitignore`

At minimum, exclude `.env*` (except sanitized `.env.example`), `.venv/`, `__pycache__/`, `.idea/`, local PostgreSQL/Qdrant volumes, model weights, `data/raw/`, `data/processed/`, `data/annotations/` if private, and unsanitized `reports/evaluation/*.json` if those contain user content. Check already-tracked files separately; `.gitignore` does not untrack them.

Do not commit manufacturer PDFs unless their license explicitly permits redistribution.

## 3. Address the release blocker

Latest automated result: **K03 REVIEW** (`source_isolation_failed:I1`). Run the PowerShell source-inspection snippet in `docs/EVALUATION.md`, fix genuine cross-manual image retrieval if present, and rerun the seven-test suite. Do not mask a genuine leak by changing expected test data.

## 4. Verify local commands

```powershell
poetry check
poetry run python -m compileall backend frontend evaluation
poetry run python evaluation/evaluate_maintidoc.py --suite full
```

Only call the automated-contract suite fully passing if the **new** output reports 7/7. Human review is a separate task.

## 5. Review stage before commit

```powershell
git status
git add README.md docs/ evaluation/human_review_template.csv
git add backend/ frontend/ evaluation/evaluate_maintidoc.py pyproject.toml poetry.lock docker-compose.yml
git diff --cached --stat
git diff --cached --check
git diff --cached --name-only
```

Inspect staged files for secrets and unauthorized or large data before committing. Adjust `git add` paths if your repository differs; do not blindly stage local model/data directories.

## 6. Commit and push a validated checkpoint

```powershell
git commit -m "docs: document MAINTiDOC multimodal prototype and evaluation"
git push origin main
git status
```

If K03 remains unresolved, label the commit as a **prototype checkpoint with known regression**, and keep the issue open. Do not describe it as a fully validated final release.

## 7. Submission evidence

- GitHub repository URL and exact commit hash (`git rev-parse HEAD`)
- README and architecture diagram
- Short video/screenshots of text retrieval, real diagram rendering, uploaded-PDF mode and intentional abstention
- Latest untouched evaluation CSV/JSON + **completed** human-review sheet
- Explicit remaining-work statement for MCP, authorization, reranker fine-tuning and MLOps
