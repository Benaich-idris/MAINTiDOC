"""Read-only inventory for MAINTiDOC fine-tuning phase F0/F1.

Run from the repository root:
    poetry run python scripts/audit_finetuning_corpus.py

Writes only data/annotations/finetuning_corpus_audit.json (ignored by Git).
No document text, training data, model downloads or database mutations.
Permission to use each source for training must be established separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

QUARANTINED_RECORDS = {"AUTO_0014"}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def role_for(path):
    parts = path.parts
    if len(parts) > 2 and parts[1].lower() == "raw":
        return "manufacturer_raw"
    if len(parts) > 2 and parts[1].lower() == "archive":
        return "archive"
    return "other_local_copy"


def inventory_pdfs(root):
    grouped = defaultdict(list)
    failures = []
    paths = sorted(p for p in (root / "data").rglob("*")
                   if p.is_file() and p.suffix.lower() == ".pdf"
                   and not p.is_symlink())
    for path in paths:
        rel = path.relative_to(root)
        try:
            digest = sha256_file(path)
            grouped[digest].append({
                "path": rel.as_posix(),
                "role": role_for(rel),
                "size_bytes": path.stat().st_size,
            })
        except OSError as exc:
            failures.append({"path": rel.as_posix(), "error_type": type(exc).__name__})

    priorities = {"manufacturer_raw": 0, "archive": 2, "other_local_copy": 1}
    documents = []
    for digest, copies in sorted(grouped.items()):
        copies.sort(key=lambda item: (priorities[item["role"]], item["path"]))
        chosen = copies[0]
        path = root / chosen["path"]
        raw = [item for item in copies if item["role"] == "manufacturer_raw"]
        families = sorted({
            Path(item["path"]).parts[2]
            for item in raw
            if len(Path(item["path"]).parts) >= 4
        })
        entry = {
            "sha256": digest,
            "canonical_path": chosen["path"],
            "source_role": chosen["role"],
            "equipment_families_from_paths": families,
            "raw_document_ids": sorted({Path(item["path"]).stem for item in raw}),
            "copies": copies,
            "training_permission": "not_assessed",
            "page_count": None,
            "pdf_status": "unreadable",
        }
        try:
            with pymupdf.open(path) as pdf:
                if pdf.needs_pass:
                    entry["pdf_status"] = "encrypted"
                elif pdf.page_count > 0:
                    entry["page_count"] = pdf.page_count
                    entry["pdf_status"] = "readable"
                else:
                    entry["pdf_status"] = "empty"
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
        documents.append(entry)
    return documents, len(paths), failures


def read_jsonl(path):
    rows, invalid = [], 0
    if not path.exists():
        return rows, invalid, False
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected object")
                rows.append(row)
            except (json.JSONDecodeError, ValueError):
                invalid += 1
    return rows, invalid, True


def audit(root):
    documents, file_count, failures = inventory_pdfs(root)
    raw = [d for d in documents if d["source_role"] == "manufacturer_raw"]
    readable_raw = [d for d in raw if d["pdf_status"] == "readable"]

    doc_id_map = defaultdict(list)
    for doc in readable_raw:
        for doc_id in doc["raw_document_ids"]:
            doc_id_map[doc_id].append(doc)

    chunk_path = root / "data/processed/chunks/text_chunks.jsonl"
    chunks, malformed_chunks, chunks_present = read_jsonl(chunk_path)
    eligible_chunks = Counter()
    chunk_ids = Counter(str(c.get("chunk_id") or "") for c in chunks)
    accepted = {}
    rejected_chunks = 0
    for chunk in chunks:
        doc_id = chunk.get("document_id")
        candidates = doc_id_map.get(doc_id, [])
        cid = chunk.get("chunk_id")
        page = chunk.get("page_number")
        if (len(candidates) != 1 or not isinstance(cid, str) or not cid
                or chunk_ids[cid] != 1
                or not isinstance(chunk.get("text"), str)
                or not chunk["text"].strip()
                or type(page) is not int
                or not 1 <= page <= candidates[0]["page_count"]):
            rejected_chunks += 1
            continue
        # Link inventory, not proof: text must be checked against the PDF in F2.
        eligible_chunks[doc_id] += 1
        accepted[cid] = (doc_id, page)

    annotation_path = root / "data/annotations/troubleshooting_verified.jsonl"
    records, malformed_records, records_present = read_jsonl(annotation_path)
    ids = Counter(str(r.get("record_id") or "") for r in records)
    approvals, seeds = Counter(), Counter()
    quarantined = 0
    for row in records:
        record_id = row.get("record_id")
        if record_id in QUARANTINED_RECORDS:
            quarantined += 1
            continue
        if row.get("verification_status") != "human_approved":
            continue
        category = str(row.get("fault_category") or "unknown")
        approvals[category] += 1
        source_chunks = row.get("source_chunks")
        doc_page = (row.get("document_id"), row.get("page_number"))
        if (isinstance(record_id, str) and record_id and ids[record_id] == 1
                and isinstance(row.get("cause"), str) and row["cause"].strip()
                and isinstance(row.get("corrective_action"), str)
                and row["corrective_action"].strip()
                and isinstance(source_chunks, list) and bool(source_chunks)
                and all(isinstance(cid, str) and accepted.get(cid) == doc_page
                        for cid in source_chunks)):
            seeds[category] += 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "F0_corpus_inventory",
        "data_scope": "local project data directory",
        "pdf_files_found": file_count,
        "unique_pdf_sha256": len(documents),
        "duplicate_copies": sum(len(d["copies"]) - 1 for d in documents),
        "unreadable_hash_files": failures,
        "unique_manufacturer_raw_pdfs": len(raw),
        "readable_manufacturer_raw_pdfs": len(readable_raw),
        "raw_families_from_paths": sorted({f for d in raw for f in d["equipment_families_from_paths"]}),
        "archive_only_pdfs": sum(d["source_role"] == "archive" for d in documents),
        "other_local_only_pdfs": sum(d["source_role"] == "other_local_copy" for d in documents),
        "minimum_document_target": 30,
        "gap_to_30_readable_raw_pdfs": max(0, 30 - len(readable_raw)),
        "training_permissions_confirmed": 0,
        "documents": documents,
        "chunks": {
            "path": chunk_path.relative_to(root).as_posix(),
            "exists": chunks_present,
            "parsed_records": len(chunks),
            "malformed_lines": malformed_chunks,
            "inventory_linkable": sum(eligible_chunks.values()),
            "not_inventory_linkable": rejected_chunks,
            "counts_by_document": dict(eligible_chunks),
        },
        "annotations": {
            "path": annotation_path.relative_to(root).as_posix(),
            "exists": records_present,
            "parsed_records": len(records),
            "malformed_lines": malformed_records,
            "human_approved_nonquarantined": sum(approvals.values()),
            "approved_by_category": dict(approvals),
            "quarantined_records": quarantined,
            "inventory_linkable_seed_records": sum(seeds.values()),
            "seed_counts_by_category": dict(seeds),
        },
        "verified_training_triplets": 0,
        "note": ("Counts are inventory checks only. Human-approved cause/remedy records "
                 "are not verified training triplets. Raw file location does not grant "
                 "training permission; content fidelity and document-group splits "
                 "must be verified separately before dataset export."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "pyproject.toml").is_file() or not (root / "data").is_dir():
        parser.error("Run at the MAINTiDOC repository root, or specify --root.")
    report = audit(root)
    output = root / "data/annotations/finetuning_corpus_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, output)
    print("\nMAINTiDOC — F0 CORPUS INVENTORY")
    for key in ("pdf_files_found", "unique_pdf_sha256", "duplicate_copies",
                "readable_manufacturer_raw_pdfs", "raw_families_from_paths",
                "gap_to_30_readable_raw_pdfs", "training_permissions_confirmed"):
        print(f"{key}: {report[key]}")
    print("\nUnique PDF sources:")
    for doc in report["documents"]:
        print(f"  {doc['canonical_path']} | {doc['page_count']} pages | "
              f"{len(doc['copies'])} copies | {doc['pdf_status']}")
    print(f"Existing chunk rows: {report['chunks']['parsed_records']}")
    print(f"Inventory-linkable chunks: {report['chunks']['inventory_linkable']}")
    print(f"Human-approved seeds: {report['annotations']['human_approved_nonquarantined']}")
    print(f"Inventory-linkable seeds: {report['annotations']['inventory_linkable_seed_records']}")
    print("Verified training triplets: 0 (no training dataset exported)")
    print(f"Report: {output.relative_to(root)}")
    print("No PDFs, models, indexes or prior annotations were modified.")


if __name__ == "__main__":
    main()
