# MAINTiDOC — Limitations and responsible use

## Intended use

Academic prototype to assist technicians with *document search*, manual illustrations and source-referenced maintenance explanations. It does **not** establish a verified diagnosis, substitute for a qualified technician, authorize maintenance work or operate machines.

## Known limitations

1. **Evidence fidelity**: a citation with a valid page identifier may not support every claim. Human source review remains required, particularly for electrical and rotating-equipment procedures.
2. **Retrieval isolation regression**: latest 7-case run reported `K03 source_isolation_failed:I1` in legacy manufacturer-KB image results. Investigate before declaring overall source isolation correct.
3. **Incomplete answers**: a Grundfos CR “possible causes” question returned only one cause in a prior successful test; the 50 mm cooling clearance was omitted in an earlier CRE answer.
4. **Latency**: latest seven-test run ranged from 6.62 to 170.87 seconds; even simple questions can take minutes on local hardware. Assignment's p95 target under 30 s has not been met/established.
5. **PDF coverage**: text-based PDFs are best supported; scans may require OCR, vector-only drawings may not be extracted, and tables may split across chunks. Development upload constraints were 25 MB and 200 pages.
6. **Model availability**: local Ollama inference can fail or repeat; bounded retries reduce but do not eliminate failures.
7. **Safety/security**: no demonstrated public-facing authentication, per-user permissions, access-group isolation, adversarial prompt-injection testing or hardened file/image access policy.
8. **Assignment coverage**: MCP history/ticket workflows with human approval, targeted reranker fine-tuning, MLflow and full experiment/version governance are not demonstrated as complete.
9. **Dataset/provenance**: only use manuals with permission; do not commit copyrighted raw manuals, model weights, secrets, uploaded customer data or unsanitized user files.

## Release decisions

- Suitable to demonstrate **locally as a research prototype**, clearly labeled.
- Not suitable for autonomous/safety-critical use or a public multi-user service without further engineering and evidence.
- Do not claim 100% accuracy, production readiness, full assignment compliance, or a completed human review.
