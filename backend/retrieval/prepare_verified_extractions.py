
import json
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "annotations"

INPUT_FILE = (
    DATA_DIR / "automatic_troubleshooting_extracted.jsonl"
)

OUTPUT_FILE = (
    DATA_DIR / "troubleshooting_review_candidates.jsonl"
)

# Known corrections based on our inspection
# of the extracted manufacturer text.
CORRECTIONS = {
    "AUTO_0006": {
        "cause": "Bearings not in line",
        "source_chunks": [
            "abb_low_voltage_motors_p26_c1",
            "abb_low_voltage_motors_p26_c2",
        ],
        "note": "Correct singular/plural transcription."
    },

    "AUTO_0015": {
        "source_chunks": [
            "grundfos_cr_manual_p30_c2",
            "grundfos_cr_manual_p30_c3",
        ],
        "note": (
            "Cause appears in c2; remedy continues "
            "into c3."
        )
    }
}

# Extracted wording requiring confirmation
# against the original rendered PDF.
SPECIAL_REVIEWS = {
    "AUTO_0014": (
        "Capacitor remedy contains suspicious text: "
        "'Turn off power and outlet capacitor.' "
        "Check original manufacturer PDF."
    )
}


def main():
    print("\nMAINTiDOC — EXTRACTION REVIEW PREPARATION")

    records = []

    with INPUT_FILE.open(
        "r", encoding="utf-8-sig"
    ) as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    corrected = 0

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        for record in records:
            record = record.copy()
            record_id = record["record_id"]

            record["source_chunks"] = list(
                record.get("claimed_source_chunks", [])
            )

            record["review_status"] = "pending"
            record["source_review_status"] = (
                "needs_manual_verification"
            )

            notes = []

            if record_id in CORRECTIONS:
                changes = CORRECTIONS[record_id]

                if "cause" in changes:
                    record["cause"] = changes["cause"]

                if "source_chunks" in changes:
                    record["source_chunks"] = (
                        changes["source_chunks"]
                    )

                notes.append(changes["note"])
                corrected += 1

            if record_id in SPECIAL_REVIEWS:
                notes.append(
                    SPECIAL_REVIEWS[record_id]
                )

            record["review_notes"] = " ".join(notes)

            record["prepared_at"] = datetime.now(
                timezone.utc
            ).isoformat()

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print(f"\nRecords processed: {len(records)}")
    print(f"Records with proposed corrections: {corrected}")
    print("Human review status: pending")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nIMPORTANT:")
    print("No records have been technically verified.")
    print("No Qdrant collections were modified.")


if __name__ == "__main__":
    main()
