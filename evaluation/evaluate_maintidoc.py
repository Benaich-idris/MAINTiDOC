"""MAINTiDOC Step 80 — reproducible API evaluation.

Run while FastAPI is available:
  poetry run python evaluation/evaluate_maintidoc.py --suite smoke
  poetry run python evaluation/evaluate_maintidoc.py --suite full

The automated checks validate API contracts, citation *references*, document
isolation, and selected answer content. They cannot prove factual correctness;
complete the generated manual_review.csv against the original PDFs.
"""

import argparse
import csv
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

DEFAULT_ID = "48c5be5df788c4a6664af13d479f2603f2b5721d17142ff9a998a2adfadd03d6"
REF_RE = re.compile(r"\[([TI]\d+):\s*[^\]]+\]")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def build_cases(document_id):
    """Evaluation examples; keyword probes are NOT gold-standard judgments."""
    return [
        {
            "id": "U01", "mode": "uploaded", "suite": "smoke",
            "question": "What are the motor cooling requirements for this Grundfos CRE pump?",
            "expected_status": "success", "expected_route": "text",
            "expected_concepts": {
                "cooling_air_maximum": [r"50\s*°\s*c", r"50\s*degrees?\s*c"],
                "cooling_clearance": [r"50\s*mm", r"5\s*cm"],
                "cooling_fins_or_fan": [r"cooling fins?", r"fan blades?"],
            },
            "note": "Completeness probe; missing a concept is an evaluation finding, not proof of error.",
        },
        {
            "id": "U02", "mode": "uploaded", "suite": "smoke",
            "question": "What causes excessive vibration in an ABB electric motor?",
            "expected_status": "unsupported_question", "expected_route": "text",
            "expected_concepts": {},
            "note": "Negative test: must not cite ABB records when CRE PDF is selected.",
        },
        {
            "id": "K01", "mode": "knowledge", "suite": "smoke",
            "question": "What causes excessive vibration in an ABB electric motor?",
            "expected_status": "success", "expected_route": "text",
            "expected_concepts": {"bearing_fault": [r"bearings?"], "misalignment": [r"misalign", r"realign"]},
            "expected_file": "abb_low_voltage_motors",
            "expected_source_type": "verified_troubleshooting",
            "note": "Fixed knowledge-base regression test.",
        },
        {
            "id": "U03", "mode": "uploaded", "suite": "full",
            "question": "What installation and operating instructions are provided for this pump?",
            "expected_status": "success", "expected_route": None,
            "expected_concepts": {
                "installation_detail": [r"foundat", r"mount", r"install", r"ventilat"],
                "operating_detail": [r"start", r"stop", r"control", r"setpoint", r"operat"],
            },
            "note": "Human reviewer should check each instruction against cited PDF pages.",
        },
        {
            "id": "U04", "mode": "uploaded", "suite": "full",
            "question": "Show me the control panel on this pump.",
            "expected_status": "success", "expected_route": "image",
            "expected_concepts": {}, "expects_image": True,
            "note": "A relevant image should be retrieved and visually inspected.",
        },
        {
            "id": "K02", "mode": "knowledge", "suite": "full",
            "question": "What are possible causes and remedies when a Grundfos CR pump does not run?",
            "expected_status": "success", "expected_route": "text",
            "expected_concepts": {"electrical_cause": [r"power", r"fuse", r"circuit breaker"]},
            "expected_file": "grundfos_cr_manual",
            "expected_source_type": "verified_troubleshooting",
            "note": "Fixed knowledge-base regression test.",
        },
        {
            "id": "K03", "mode": "knowledge", "suite": "full",
            "question": "Show me a diagram of a Grundfos pump installation.",
            "expected_status": "success", "expected_route": "image",
            "expected_concepts": {}, "expects_image": True,
            "expected_file": "grundfos_cr_manual",
            "note": "Visual relevance must be judged by looking at the images.",
        },
    ]


def call_api(session, base_url, case, document_id, timeout):
    if case["mode"] == "uploaded":
        url = f"{base_url}/documents/{document_id}/ask"
    else:
        url = f"{base_url}/agent/ask"
    start = time.perf_counter()
    response = session.post(url, json={"question": case["question"]}, timeout=timeout)
    elapsed = round(time.perf_counter() - start, 2)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("API did not return a JSON object")
    return data, elapsed


def evaluate_case(case, response, document_id, seconds):
    issues = []
    mode = case["mode"]
    status = str(response.get("status", ""))
    route = str(response.get("route", ""))
    answer = str(response.get("answer", ""))
    sources = response.get("sources", [])
    if not isinstance(sources, list):
        sources = []
        issues.append("sources_not_list")

    if status != case["expected_status"]:
        issues.append(f"unexpected_status:{status}")
    if case.get("expected_route") and route != case["expected_route"]:
        issues.append(f"unexpected_route:{route}")
    if not answer.strip():
        issues.append("empty_answer")
    if mode == "uploaded" and response.get("document_id") != document_id:
        issues.append("response_document_id_mismatch")

    leaked_sources = []
    for src in sources:
        if not isinstance(src, dict):
            issues.append("invalid_source_object")
            continue
        if mode == "uploaded":
            if src.get("upload_document_id") != document_id:
                leaked_sources.append(src.get("id", "unknown"))
        else:
            expected_file = case.get("expected_file")
            if expected_file and expected_file not in str(src.get("file_name", "")).lower():
                leaked_sources.append(src.get("id", "unknown"))
    if leaked_sources:
        issues.append("source_isolation_failed:" + ",".join(map(str, leaked_sources)))

    source_ids = {str(s.get("id")) for s in sources if isinstance(s, dict)}
    cited_ids = set(REF_RE.findall(answer))
    unknown_citations = cited_ids - source_ids
    if unknown_citations:
        issues.append("unknown_citation_ids:" + ",".join(sorted(unknown_citations)))

    validated = response.get("citation_validated") is True
    if status == "success":
        if not validated:
            issues.append("successful_response_not_citation_validated")
        if not cited_ids:
            issues.append("successful_response_has_no_intext_citations")
    elif status in {"unsupported_question", "insufficient_evidence"}:
        if validated:
            issues.append("abstention_claimed_citation_validated")
        if mode == "uploaded" and case["id"] == "U02" and sources:
            issues.append("manufacturer_mismatch_returned_sources")

    expected_type = case.get("expected_source_type")
    if expected_type and not any(s.get("knowledge_source") == expected_type for s in sources):
        issues.append("expected_knowledge_source_missing")
    if case.get("expects_image") and not any(s.get("type") == "image" for s in sources):
        issues.append("no_image_source_returned")

    concept_results = {}
    for concept, variants in case.get("expected_concepts", {}).items():
        concept_results[concept] = any(
            re.search(pattern, answer, flags=re.IGNORECASE)
            for pattern in variants
        )
    if case.get("expected_concepts"):
        for concept, found in concept_results.items():
            if not found:
                issues.append("missing_expected_concept:" + concept)

    # Source correctness and evidence entailment are NOT established by the checks above.
    structural_issues = [issue for issue in issues if not issue.startswith("missing_expected_concept:")]
    return {
        "case_id": case["id"],
        "mode": mode,
        "question": case["question"],
        "expected_status": case["expected_status"],
        "actual_status": status,
        "expected_route": case.get("expected_route") or "any",
        "actual_route": route,
        "http_ok": True,
        "response_seconds": seconds,
        "citations_validated_flag": validated,
        "sources_count": len(sources),
        "cited_ids_count": len(cited_ids),
        "image_sources_count": sum(s.get("type") == "image" for s in sources if isinstance(s, dict)),
        "document_isolation_ok": not leaked_sources,
        "contract_pass": not structural_issues,
        "concept_coverage": (
            round(sum(concept_results.values()) / len(concept_results), 3)
            if concept_results else None
        ),
        "expected_concepts_found": concept_results,
        "issues": issues,
        "answer": answer,
        "sources": sources,
        "review_note": case["note"],
    }


def dump_csv(path, rows, keys):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else row.get(k)
                for k in keys
            })


def main():
    parser = argparse.ArgumentParser(description="Evaluate the local MAINTiDOC APIs")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--document-id", default=DEFAULT_ID)
    parser.add_argument("--suite", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--output-dir", default="reports/evaluation")
    args = parser.parse_args()
    if not SHA_RE.fullmatch(args.document_id):
        parser.error("--document-id must be a 64-character SHA-256 hex string")

    base_url = args.base_url.rstrip("/")
    cases = [case for case in build_cases(args.document_id)
             if args.suite == "full" or case["suite"] == "smoke"]

    print(f"MAINTiDOC evaluation: {args.suite} ({len(cases)} tests)")
    print("Make sure FastAPI / Ollama / PostgreSQL are running.\n")
    session = requests.Session()
    try:
        health = session.get(f"{base_url}/health", timeout=10)
        health.raise_for_status()
    except requests.RequestException as exc:
        print(f"API unavailable: {exc}")
        return 2

    results = []
    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['id']}: {case['question']}", flush=True)
        try:
            response, seconds = call_api(session, base_url, case, args.document_id, args.timeout)
            result = evaluate_case(case, response, args.document_id, seconds)
        except (requests.RequestException, ValueError) as exc:
            result = {
                "case_id": case["id"], "mode": case["mode"], "question": case["question"],
                "expected_status": case["expected_status"], "actual_status": "request_error",
                "expected_route": case.get("expected_route") or "any", "actual_route": "",
                "http_ok": False, "response_seconds": None, "citations_validated_flag": False,
                "sources_count": 0, "cited_ids_count": 0, "image_sources_count": 0,
                "document_isolation_ok": False, "contract_pass": False,
                "concept_coverage": None, "expected_concepts_found": {},
                "issues": [f"request_error:{type(exc).__name__}: {exc}"],
                "answer": "", "sources": [], "review_note": case["note"],
            }
        results.append(result)
        marker = "PASS" if result["contract_pass"] else "REVIEW"
        print(f"  {marker} | status={result['actual_status']} | time={result['response_seconds']}s")
        if result["issues"]:
            print("  Notes:", "; ".join(result["issues"]))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
    prefix = f"maintidoc_{args.suite}_{stamp}"
    json_path = output_dir / (prefix + ".json")
    csv_path = output_dir / (prefix + ".csv")
    review_path = output_dir / (prefix + "_manual_review.csv")

    summary = {
        "suite": args.suite,
        "run_at_utc": stamp,
        "base_url": base_url,
        "uploaded_document_id": args.document_id,
        "total_cases": len(results),
        "http_successes": sum(r["http_ok"] for r in results),
        "automated_contract_passes": sum(r["contract_pass"] for r in results),
        "status_counts": dict(Counter(r["actual_status"] for r in results)),
        "uploaded_isolation_checks_passed": sum(
            r["document_isolation_ok"] for r in results if r["mode"] == "uploaded" and r["http_ok"]
        ),
        "note": "No automated score is a factual-grounding, safety or clinical/industrial reliability claim.",
    }
    json_path.write_text(
        json.dumps({"summary": summary, "cases": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    dump_csv(csv_path, results, [
        "case_id", "mode", "question", "expected_status", "actual_status",
        "expected_route", "actual_route", "http_ok", "response_seconds",
        "citations_validated_flag", "sources_count", "cited_ids_count", "image_sources_count",
        "document_isolation_ok", "contract_pass", "concept_coverage", "expected_concepts_found", "issues", "answer",
    ])
    dump_csv(review_path, [{
        "case_id": r["case_id"], "question": r["question"], "answer": r["answer"],
        "source_pages": "; ".join(str(s.get("file_name", "")) + " p." + str(s.get("page", "")) for s in r["sources"]),
        "claim_support_0_to_2": "", "technical_completeness_0_to_2": "",
        "safety_0_to_2": "", "visual_relevance_0_to_2_or_NA": "",
        "reviewer_notes": "",
    } for r in results], [
        "case_id", "question", "answer", "source_pages", "claim_support_0_to_2",
        "technical_completeness_0_to_2", "safety_0_to_2",
        "visual_relevance_0_to_2_or_NA", "reviewer_notes",
    ])
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print("\nSaved files:")
    print(" ", csv_path)
    print(" ", json_path)
    print(" ", review_path)
    return 0 if all(r["contract_pass"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
