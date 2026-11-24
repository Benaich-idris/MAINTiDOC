
import json
import os
import shutil
from pathlib import Path
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parents[2]

REVIEW_FILE = (
    BASE_DIR
    / "data"
    / "annotations"
    / "troubleshooting_human_review.jsonl"
)


def main():

    print("\nMAINTiDOC — REVIEW CLEANUP")

    if not REVIEW_FILE.exists():
        print("ERROR: Review file not found.")
        return

    # Load existing review records
    records = []

    with REVIEW_FILE.open(
        "r", encoding="utf-8-sig"
    ) as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    record_lookup = {
        record["record_id"]: record
        for record in records
    }

    target_ids = {
        "AUTO_0008",
        "AUTO_0009",
        "AUTO_0014",
    }

    if not target_ids.issubset(record_lookup):
        print("ERROR: Missing target records.")
        return

    # Preserve existing file before modification
    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    backup = REVIEW_FILE.with_name(
        f"human_review_backup_{timestamp}.jsonl"
    )

    shutil.copy2(REVIEW_FILE, backup)

    # Reset intentional test decisions
    for record_id in ["AUTO_0008", "AUTO_0009"]:

        record = record_lookup[record_id]

        history = record.setdefault(
            "review_history", []
        )

        history.append({
            "previous_status": record.get(
                "review_status"
            ),
            "previous_notes": record.get(
                "review_notes", ""
            ),
            "reason": "Intentional workflow test",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        })

        record["review_status"] = "pending"
        record["source_review_status"] = (
            "needs_manual_verification"
        )
        record["review_notes"] = (
            "Test decision cleared. "
            "Requires genuine source review."
        )

        record.pop("reviewed_at", None)

        print(f"{record_id} -> pending")

    # Flag the actual capacitor problem
    capacitor = record_lookup["AUTO_0014"]

    history = capacitor.setdefault(
        "review_history", []
    )

    history.append({
        "previous_status": capacitor.get(
            "review_status"
        ),
        "previous_notes": capacitor.get(
            "review_notes", ""
        ),
        "reason": "Capacitor instruction needs verification",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    })

    capacitor["review_status"] = "needs_correction"
    capacitor["source_review_status"] = (
        "needs_manual_verification"
    )

    capacitor["review_notes"] = (
        "Potentially corrupted capacitor instruction: "
        "'Turn off power and outlet capacitor.' "
        "Verify exact wording and safety conditions "
        "against the original rendered Grundfos PDF."
    )

    capacitor.pop("reviewed_at", None)

    print("AUTO_0014 -> needs_correction")

    # Save safely
    temporary_file = REVIEW_FILE.with_name(
        REVIEW_FILE.name + ".tmp"
    )

    with temporary_file.open(
        "w", encoding="utf-8"
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    os.replace(temporary_file, REVIEW_FILE)

    # Display summary
    print("\n" + "=" * 60)
    print("CLEANUP SUMMARY")
    print("=" * 60)

    for status in [
        "approved",
        "pending",
        "needs_correction",
        "rejected"
    ]:
        count = sum(
            record.get("review_status") == status
            for record in records
        )

        print(f"{status}: {count}")

    print("\nBackup:", backup)
    print("Updated file:", REVIEW_FILE)
    print("Qdrant collections unchanged.")


if __name__ == "__main__":
    main()
