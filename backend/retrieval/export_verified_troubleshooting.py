
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "annotations"

INPUT_FILE = (
    DATA_DIR / "troubleshooting_human_review.jsonl"
)

OUTPUT_FILE = (
    DATA_DIR / "troubleshooting_verified.jsonl"
)

REPORT_FILE = (
    DATA_DIR / "verified_extraction_report.json"
)

# Explicitly quarantine the ambiguous capacitor record.
QUARANTINED_IDS = {"AUTO_0014"}

REQUIRED_FIELDS = [
    "record_id",
    "equipment_family",
    "fault_category",
    "cause",
    "corrective_action",
    "document",
    "page",
    "source_chunks",
]


def load_records(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            record = json.loads(line)

            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid record at line {line_number}"
                )

            records.append(record)

    return records


def validate_record(record):
    for field in REQUIRED_FIELDS:
        value = record.get(field)

        if value is None or value == "":
            return False, f"Missing field: {field}"

    if (
        not isinstance(record["source_chunks"], list)
        or not record["source_chunks"]
        or not all(
            isinstance(chunk, str) and chunk.strip()
            for chunk in record["source_chunks"]
        )
    ):
        return False, "Invalid source chunks"

    if record.get("review_status") != "approved":
        return False, "Not approved"

    if record.get("source_review_status") != "human_verified":
        return False, "Source not human-verified"

    if record["record_id"] in QUARANTINED_IDS:
        return False, "Quarantined technical instruction"

    return True, "Valid"


def build_verified_record(record):
    return {
        "record_id": record["record_id"],
        "equipment_family": record["equipment_family"],
        "fault_category": record["fault_category"],
        "cause": record["cause"],
        "corrective_action": record["corrective_action"],
        "document_id": record["document"],
        "page_number": record["page"],
        "source_chunks": record["source_chunks"],
        "verification_status": "human_approved",
        "verified_at": record.get("reviewed_at"),
    }


def atomic_write_jsonl(path, records):
    temp = path.with_name(path.name + ".tmp")

    with temp.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    os.replace(temp, path)


def main():
    print("\nMAINTiDOC — VERIFIED EXTRACTION EXPORT")

    records = load_records(INPUT_FILE)

    verified = []
    excluded = []
    seen_ids = set()

    for record in records:
        record_id = record.get("record_id")

        if not record_id or record_id in seen_ids:
            raise ValueError(
                f"Missing or duplicate record ID: {record_id}"
            )

        seen_ids.add(record_id)

        valid, reason = validate_record(record)

        if valid:
            verified.append(build_verified_record(record))
        else:
            excluded.append({
                "record_id": record_id,
                "review_status": record.get("review_status"),
                "reason": reason,
            })

    # Ensure no quarantined record can enter the export.
    assert not any(
        record["record_id"] in QUARANTINED_IDS
        for record in verified
    )

    # Save the approved dataset.
    atomic_write_jsonl(OUTPUT_FILE, verified)

    status_counts = Counter(
        record.get("review_status", "unknown")
        for record in records
    )

    category_counts = Counter(
        record["fault_category"]
        for record in verified
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_file": str(INPUT_FILE),
        "total_reviewed": len(records),
        "review_status_counts": dict(status_counts),
        "total_exported": len(verified),
        "total_excluded": len(excluded),
        "category_counts": dict(category_counts),
        "excluded_records": excluded,
        "qdrant_modified": False,
    }

    temp_report = REPORT_FILE.with_name(
        REPORT_FILE.name + ".tmp"
    )

    with temp_report.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    os.replace(temp_report, REPORT_FILE)

    print("\n" + "=" * 65)
    print("EXPORT SUMMARY")
    print("=" * 65)

    print(f"Total reviewed: {len(records)}")
    print(f"Verified records exported: {len(verified)}")
    print(f"Excluded records: {len(excluded)}")

    print("\nExported records by category:")

    for category, count in sorted(
        category_counts.items()
    ):
        print(f"  {category}: {count}")

    print("\nExcluded records:")

    for item in excluded:
        print(
            f"  {item['record_id']} — {item['reason']}"
        )

    print(f"\nVerified dataset: {OUTPUT_FILE}")
    print(f"Validation report: {REPORT_FILE}")

    print("\nExisting Qdrant collections unchanged.")


if __name__ == "__main__":
    main()
