"""MAINTiDOC: local copyright/permission evidence inventory.

Run from the project root:
    poetry run python scripts/audit_manual_licenses.py

Only writes a NEW report directory under data/annotations/finetuning/.
No network, model, OCR, index, PDF or permission-registry modifications.
Heuristic textual signals are NOT legal determinations or authorizations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

# Rules deliberately indicate evidence signals, not license conclusions.
RULES = {
    "ai_explicit_signal": [
        r"\b(?:artificial intelligence|machine learning|model training|training (?:of |an? )?(?:ai|models?)|text and data mining|text[- ]and[- ]data[- ]mining|generative ai)\b",
    ],
    "possible_permission": [
        r"\b(?:reproduction|copying|redistribution)\s+(?:of\s+[^.;]{1,160}\s+)?(?:is|are)\s+(?:expressly\s+)?(?:authorized|authorised|permitted|allowed)\b",
        r"\b(?:may|can)\s+(?:be\s+)?(?:freely\s+)?(?:reproduc(?:e|ed)|cop(?:y|ied)|redistribut(?:e|ed))\b",
        r"\b(?:permission|right)\s+(?:is\s+)?(?:hereby\s+)?granted\b",
        r"\bcreative commons\b|\bcc[ -]by(?:[ -](?:sa|nc|nd))*\b|\bcc0\b|\bpublic domain\b",
        r"\breproduction\b[^.;]{0,170}\b(?:est autoris[ée]e|est permise|está autorizada|es permitida|é permitida|é autorizada)\b",
        r"\b(?:vervielfältigung|nachdruck)\b[^.;]{0,120}\b(?:ist gestattet|ist erlaubt)\b",
    ],
    "restriction": [
        r"\ball rights reserved\b|\btous droits réservés\b|\balle rechte vorbehalten\b|\btodos los derechos reservados\b|\btodos os direitos reservados\b",
        r"\b(?:prior|previous|express|written|explicit)\s+(?:written\s+)?(?:consent|permission|authorization|authorisation|approval)\b",
        r"\b(?:without|unless)\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?(?:permission|consent|authoriz(?:ation|ation of)|authorisation)\b",
        r"\bunauthori[sz]ed\s+(?:reproduction|copying|modification|distribution|use)\b",
        r"\b(?:reproduction|copying|distribution|redistribution|reprinting|modification)\b[^.;]{0,160}\b(?:is prohibited|are prohibited|is forbidden|not permitted|not allowed|not authorized|not authorised|interdite|prohibida|verboten)\b",
        r"\b(?:may not|must not|shall not|cannot)\s+(?:be\s+)?(?:reproduc(?:e|ed)|cop(?:y|ied)|redistribut(?:e|ed)|distribut(?:e|ed)|modif(?:y|ied))\b",
        r"\b(?:for|solely for)\s+(?:personal|private|internal|non-commercial|educational)\s+use\s+only\b",
        r"\b(?:sans\s+(?:l['’]\s*)?autorisation|sin autorizaci[oó]n|sem autoriza[çc][ãa]o|ohne genehmigung|ohne zustimmung)\b",
    ],
    "copyright_notice": [
        r"©|\(c\)\s*\d{4}|\bcopyright\b|\bdroits d['’]auteur\b|\burheberrecht\b|\bderechos de autor\b|\bdireitos autorais\b",
        r"\b(?:terms of use|conditions of use|license terms|licence terms|conditions d['’]utilisation|nutzungsbedingungen)\b",
    ],
}

COMPILED = {key: [re.compile(p, re.I) for p in patterns] for key, patterns in RULES.items()}
MAX_EXAMPLES_PER_SIGNAL = 12
MAX_PAGE_ERROR_EXAMPLES = 10
FAMILIES = ("motors", "pumps")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text):
    # PDF words can contain discretionary hyphenation or line breaks.
    text = text.replace("\u00ad", "").replace("\u0002", "")
    text = re.sub(r"(?<=\w)-[ \t]*\r?\n[ \t]*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def classify(counts, status):
    if status != "complete":
        return "INCOMPLETE_SCAN_REVIEW"
    if counts["restriction"] and counts["possible_permission"]:
        return "MIXED_SIGNALS_REVIEW"
    if counts["restriction"]:
        return "RESTRICTION_SIGNAL"
    if counts["possible_permission"]:
        return "POTENTIALLY_PERMISSIVE"
    if counts["ai_explicit_signal"]:
        return "AI_TERMS_REVIEW"
    if counts["copyright_notice"]:
        return "COPYRIGHT_NOTICE_ONLY"
    return "NO_LICENSE_SIGNAL_FOUND"


def scan_pdf(path):
    counts = Counter()
    grouped = defaultdict(dict)
    pages_total = text_pages = 0
    errors = []
    page_error_count = 0
    status = "complete"
    try:
        with pymupdf.open(path) as pdf:
            pages_total = pdf.page_count
            if not pdf.is_pdf or pdf.needs_pass or not pages_total:
                raise ValueError("Unreadable, encrypted or empty PDF")
            for idx in range(pages_total):
                try:
                    text = normalize(pdf[idx].get_text())
                except Exception as exc:
                    page_error_count += 1
                    if len(errors) < MAX_PAGE_ERROR_EXAMPLES:
                        errors.append({"page": idx + 1, "error": type(exc).__name__})
                    continue
                if len(text) < 20:
                    continue
                text_pages += 1
                for signal, patterns in COMPILED.items():
                    for pattern in patterns:
                        for match in pattern.finditer(text):
                            counts[signal] += 1
                            # Preserve page-specific context; group recurring notices.
                            # This is normalized extracted text, not an exact OCR transcription.
                            snippet = text[max(0, match.start() - 65):min(len(text), match.end() + 115)]
                            key = snippet.casefold()
                            examples = grouped[signal]
                            if key in examples:
                                if idx + 1 not in examples[key]["pdf_pages"]:
                                    examples[key]["pdf_pages"].append(idx + 1)
                            elif len(examples) < MAX_EXAMPLES_PER_SIGNAL:
                                examples[key] = {"signal": signal, "pdf_pages": [idx + 1],
                                                 "matched_text": match.group(), "context": snippet}
            if page_error_count or not text_pages:
                status = "incomplete"
    except Exception as exc:
        status = "unreadable"
        errors.append({"error": type(exc).__name__, "message": str(exc)})
    counts = {name: counts[name] for name in COMPILED}
    return {
        "pdf_pages": pages_total, "text_pages": text_pages,
        "pages_without_substantial_text": max(0, pages_total - text_pages - page_error_count),
        "page_extraction_error_count": page_error_count, "errors": errors,
        "scan_status": status,
        "classification": classify(counts, status),
        "signal_counts": counts,
        "evidence": [item for signal in COMPILED for item in grouped[signal].values()],
        "review_required": True,
    }


def sources(root):
    registry_path = root / "data/annotations/finetuning_corpus_review/source_review.csv"
    stage_dir = registry_path.parent / "pdfs"
    found, issues = [], []
    for family in FAMILIES:
        for path in sorted((root / "data" / "raw" / family).rglob("*")):
            if path.is_file() and path.suffix.lower() == ".pdf":
                if not path.resolve().is_relative_to((root / "data" / "raw" / family).resolve()):
                    issues.append({"path": str(path), "reason": "raw_path_outside_family"})
                    continue
                found.append({"source_id": "RAW:" + path.stem, "file_path": path,
                              "equipment_family": family, "manufacturer": "",
                              "source_url": "", "prior_permission_status": "not_verified_by_audit",
                              "prior_permission_basis": "", "expected_sha256": "", "role": "raw"})
    if not registry_path.is_file():
        issues.append({"path": str(registry_path), "reason": "source_registry_missing"})
        return found, issues
    with registry_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            path = root / row["staged_path"]
            family = row["equipment_family"]
            if (family not in FAMILIES
                or not path.resolve().is_relative_to((stage_dir / family).resolve())
                or path.suffix.lower() != ".pdf"):
                issues.append({"source_id": row["source_id"], "reason": "invalid_staged_path"})
                continue
            if row["download_status"] not in {"ready_for_review", "duplicate", "ocr_review_required"}:
                issues.append({"source_id": row["source_id"], "reason": row["download_status"]})
                continue
            if not path.is_file():
                issues.append({"source_id": row["source_id"], "reason": "missing_staged_pdf"})
                continue
            found.append({"source_id": row["source_id"], "file_path": path,
                          "equipment_family": family, "manufacturer": row["manufacturer"],
                          "source_url": row["source_url"],
                          "prior_permission_status": row.get("permission_status", ""),
                          "prior_permission_basis": row.get("permission_basis", ""),
                          "expected_sha256": row.get("sha256", ""), "role": "staged"})
    return found, issues


def csv_write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(root):
    items, issues = sources(root)
    groups = {}
    for row in items:
        path = row["file_path"]
        try:
            sha = digest(path)
        except OSError as exc:
            issues.append({"source_id": row["source_id"], "reason": type(exc).__name__})
            continue
        if row["role"] == "staged" and row["expected_sha256"] != sha:
            issues.append({"source_id": row["source_id"], "reason": "registry_hash_missing_or_mismatched"})
            continue
        alias = {k: v for k, v in row.items() if k != "file_path"}
        alias["path"] = path.relative_to(root).as_posix()
        if sha not in groups:
            groups[sha] = {"path": path, "aliases": []}
        groups[sha]["aliases"].append(alias)
    records = []
    for i, (sha, group) in enumerate(groups.items(), 1):
        path = group["path"]
        aliases = group["aliases"]
        # Prefer source registry metadata when a promoted copy also exists.
        lead = next((a for a in aliases if a["role"] == "staged"), aliases[0])
        result = scan_pdf(path)
        result.update(sha256=sha, source_id=lead["source_id"], filename=path.name,
                      equipment_family=lead["equipment_family"], manufacturer=lead["manufacturer"],
                      source_url=lead["source_url"], path=path.relative_to(root).as_posix(),
                      aliases=aliases, prior_permission_status=lead["prior_permission_status"])
        records.append(result)
        print(f"[{i:02}/{len(groups):02}] {lead['source_id']} | {path.name} | "
              f"{result['classification']} | {result['text_pages']}/{result['pdf_pages']} text pages", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = root / "data/annotations/finetuning" / f"license_audit_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    summary = {
        "source_entries": len(items), "unique_pdfs_scanned": len(records),
        "raw_copies": sum(r["role"] == "raw" for r in items),
        "staged_copies": sum(r["role"] == "staged" for r in items),
        "unique_by_family": dict(Counter(r["equipment_family"] for r in records)),
        "classifications": dict(Counter(r["classification"] for r in records)),
        "pdf_pages": sum(r["pdf_pages"] for r in records),
        "text_pages": sum(r["text_pages"] for r in records),
        "page_extraction_error_count": sum(r["page_extraction_error_count"] for r in records),
        "source_issues": issues,
        "new_permissions_granted": 0,
        "note": "Regex signals are not legal determinations. PDF text only; scanned images, missing text, other languages, external terms and license scope require separate review. No permissions changed.",
    }
    (directory / "license_audit.json").write_text(json.dumps({"summary": summary, "documents": records},
                                                              ensure_ascii=False, indent=2), encoding="utf-8")
    overview = []
    evidence = []
    for rec in records:
        row = dict(rec)
        for key, val in rec["signal_counts"].items():
            row[key + "_matches"] = val
        row["human_decision"] = "pending"
        row["permission_basis"] = ""
        overview.append(row)
        for entry in rec["evidence"]:
            evidence.append({"source_id": rec["source_id"], "filename": rec["filename"],
                             "sha256": rec["sha256"], "source_url": rec["source_url"],
                             **entry, "pdf_pages": ", ".join(str(n) for n in entry["pdf_pages"])})
    csv_write(directory / "license_review.csv",
              ["source_id", "filename", "equipment_family", "manufacturer", "path", "source_url",
               "sha256", "pdf_pages", "text_pages", "pages_without_substantial_text",
               "scan_status", "classification", *[k+"_matches" for k in COMPILED],
               "prior_permission_status", "human_decision", "permission_basis"], overview)
    csv_write(directory / "license_evidence.csv",
              ["source_id", "filename", "sha256", "source_url", "signal", "pdf_pages",
               "matched_text", "context"], evidence)
    print("\nLICENSE AUDIT SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Private report directory: {directory.relative_to(root)}")
    print("No PDFs, authorization records, databases, models or indexes modified.")
    return summary, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "pyproject.toml").is_file() or not (root / "data").is_dir():
        parser.error("Run from MAINTiDOC root or use --root")
    print("MAINTiDOC — F2 CORPUS LICENSE EVIDENCE AUDIT")
    run(root)


if __name__ == "__main__":
    main()
