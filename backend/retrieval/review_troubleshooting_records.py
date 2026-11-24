
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "annotations"

INPUT_FILE = (
    DATA_DIR / "troubleshooting_review_candidates.jsonl"
)

OUTPUT_FILE = (
    DATA_DIR / "troubleshooting_human_review.jsonl"
)

COLLECTION = "maintidoc_documents"
QDRANT_URL = "http://localhost:6333"

VALID_STATUSES = {
    "approved",
    "rejected",
    "needs_correction",
    "pending",
}


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def save_jsonl(records, path):
    """Atomically save review progress."""
    temp_path = path.with_name(path.name + ".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    os.replace(temp_path, path)


def load_source_chunks(client):
    chunks = {}
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")

            if chunk_id:
                chunks[chunk_id] = payload

        if offset is None:
            break

    return chunks


def display_record(record, index, total, chunks):
    print("\n" + "=" * 75)
    print(
        f"RECORD {index}/{total} | "
        f"{record.get('record_id')}"
    )
    print("=" * 75)

    print("Fault:", record.get("fault_category"))
    print("Cause:", record.get("cause"))
    print(
        "Corrective action:",
        record.get("corrective_action")
    )
    print("Document:", record.get("document"))
    print("Page:", record.get("page"))
    print(
        "Current review status:",
        record.get("review_status", "pending")
    )
    print(
        "Review notes:",
        record.get("review_notes", "")
    )

    print("\n--- CLAIMED SOURCE EVIDENCE ---")

    source_ids = record.get("source_chunks", [])

    if not isinstance(source_ids, list) or not source_ids:
        print("WARNING: No valid source IDs listed.")
        return False

    all_valid = True

    for chunk_id in source_ids:
        print("\n" + "-" * 65)
        print("Chunk:", chunk_id)

        payload = chunks.get(chunk_id)

        if payload is None:
            print("WARNING: Chunk not found in Qdrant.")
            all_valid = False
            continue

        if (
            payload.get("document_id")
            != record.get("document")
            or str(payload.get("page_number"))
            != str(record.get("page"))
        ):
            print("WARNING: Document/page mismatch.")
            all_valid = False
            continue

        print("Source text:")
        print(payload.get("text", ""))

    return all_valid


def review_record(record, sources_valid):
    print("\nREVIEW OPTIONS")
    print("a = Approved")
    print("r = Rejected")
    print("c = Needs correction")
    print("p = Pending / skip")
    print("q = Save and quit")

    while True:
        choice = input("\nYour decision: ").strip().lower()

        if choice == "q":
            return "quit"

        mapping = {
            "a": "approved",
            "r": "rejected",
            "c": "needs_correction",
            "p": "pending",
        }

        if choice not in mapping:
            print("Invalid option. Try again.")
            continue

        status = mapping[choice]

        if status == "approved" and not sources_valid:
            print(
                "Cannot approve: source IDs are missing "
                "or have incorrect document/page metadata."
            )
            continue

        if status == "approved":
            print(
                "\nApproval requires checking the original "
                "rendered manufacturer PDF, not just "
                "the extracted text."
            )

            confirmation = input(
                "Did you verify the cause, complete "
                "remedy, conditions and citations "
                "against that PDF? (yes/no): "
            ).strip().lower()

            if confirmation != "yes":
                print("Approval cancelled.")
                continue

        if status in {"rejected", "needs_correction"}:
            while True:
                note = input(
                    "Explain the issue: "
                ).strip()

                if note:
                    break

                print("A review note is required.")
        elif status == "approved":
            note = input(
                "Optional verification note: "
            ).strip()
        else:
            note = ""

        existing_notes = record.get("review_notes", "")

        if note:
            record["review_notes"] = (
                f"{existing_notes}\n{note}".strip()
            )

        record["review_status"] = status
        record["source_review_status"] = (
            "human_verified"
            if status == "approved"
            else "not_verified"
        )

        record["reviewed_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        return status


def main():
    print("\nMAINTiDOC — HUMAN EVIDENCE REVIEW")

    if OUTPUT_FILE.exists():
        print("Resuming existing review file.")
        records = load_jsonl(OUTPUT_FILE)
    else:
        records = load_jsonl(INPUT_FILE)

    print("\nConnecting to Qdrant...")
    client = QdrantClient(url=QDRANT_URL)
    chunks = load_source_chunks(client)

    print(f"Records: {len(records)}")
    print(f"Available PDF chunks: {len(chunks)}")

    print(
        "\nUse the original manufacturer PDF to "
        "verify each proposed cause-remedy pair."
    )

    total = len(records)

    for index, record in enumerate(records, start=1):

        if record.get("review_status") in {
            "approved",
            "rejected",
            "needs_correction",
        }:
            continue

        sources_valid = display_record(
            record, index, total, chunks
        )

        decision = review_record(
            record, sources_valid
        )

        if decision == "quit":
            save_jsonl(records, OUTPUT_FILE)
            print("\nReview progress saved.")
            break

        save_jsonl(records, OUTPUT_FILE)
        print(f"\nSaved: {decision}")

    print("\n" + "=" * 65)
    print("HUMAN REVIEW SUMMARY")
    print("=" * 65)

    for status in sorted(VALID_STATUSES):
        count = sum(
            record.get("review_status") == status
            for record in records
        )

        print(f"{status}: {count}")

    print(f"\nReview file: {OUTPUT_FILE}")
    print("Qdrant collections were not modified.")


if __name__ == "__main__":
    main()
