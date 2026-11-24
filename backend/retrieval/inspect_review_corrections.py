
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

REVIEW_FILE = (
    BASE_DIR
    / "data"
    / "annotations"
    / "troubleshooting_human_review.jsonl"
)


def main():

    print("\nMAINTiDOC — CORRECTION INSPECTION")

    if not REVIEW_FILE.exists():
        print("Review file not found.")
        return

    total = 0

    with REVIEW_FILE.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            if record.get(
                "review_status"
            ) != "needs_correction":
                continue

            total += 1

            print("\n" + "=" * 70)
            print(
                "RECORD:",
                record.get("record_id")
            )
            print("=" * 70)

            print(
                "Fault category:",
                record.get("fault_category")
            )

            print(
                "Cause:",
                record.get("cause")
            )

            print(
                "Corrective action:",
                record.get("corrective_action")
            )

            print(
                "Document:",
                record.get("document")
            )

            print(
                "Page:",
                record.get("page")
            )

            print(
                "Source chunks:",
                record.get("source_chunks")
            )

            print(
                "\nREVIEWER NOTES:"
            )

            print(
                record.get(
                    "review_notes",
                    "No notes available."
                )
            )

    print("\n" + "=" * 70)
    print("CORRECTION SUMMARY")
    print("=" * 70)

    print(
        f"Records requiring correction: {total}"
    )


if __name__ == "__main__":
    main()
