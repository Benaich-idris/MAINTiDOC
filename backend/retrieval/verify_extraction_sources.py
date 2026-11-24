
import csv
import json
import re
from pathlib import Path

from qdrant_client import QdrantClient


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "annotations"

INPUT_FILE = (
    DATA_DIR / "automatic_troubleshooting_extracted.jsonl"
)

OUTPUT_FILE = (
    DATA_DIR / "extraction_source_audit.csv"
)

COLLECTION = "maintidoc_documents"


def normalize(text):
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def load_records():
    records = []

    with INPUT_FILE.open(
        "r", encoding="utf-8-sig"
    ) as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def load_chunks(client):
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


def phrase_found(phrase, texts):
    target = normalize(phrase)

    if not target:
        return False

    return any(
        target in normalize(text)
        for text in texts
    )


def verify_record(record, chunks):

    claimed_ids = record.get(
        "claimed_source_chunks", []
    )

    if not isinstance(claimed_ids, list):
        claimed_ids = []

    document = record.get("document")
    page = str(record.get("page"))

    page_chunks = {
        chunk_id: payload
        for chunk_id, payload in chunks.items()
        if (
            payload.get("document_id") == document
            and str(payload.get("page_number")) == page
        )
    }

    valid_claimed = [
        chunk_id
        for chunk_id in claimed_ids
        if chunk_id in page_chunks
    ]

    claimed_texts = [
        page_chunks[chunk_id].get("text", "")
        for chunk_id in valid_claimed
    ]

    page_texts = [
        payload.get("text", "")
        for payload in page_chunks.values()
    ]

    cause = record.get("cause", "")
    remedy = record.get("corrective_action", "")

    cause_claimed = phrase_found(
        cause, claimed_texts
    )

    cause_page = phrase_found(
        cause, page_texts
    )

    remedy_claimed = phrase_found(
        remedy, claimed_texts
    )

    remedy_page = phrase_found(
        remedy, page_texts
    )

    # These are textual checks, not
    # technical correctness judgments.
    if (
        len(valid_claimed) != len(claimed_ids)
        or not page_chunks
    ):
        status = "SOURCE_REFERENCE_INVALID"

    elif cause_claimed and remedy_claimed:
        status = "TEXT_FOUND_IN_CLAIMED_CHUNKS"

    elif cause_page and remedy_page:
        status = "TEXT_FOUND_ON_PAGE_REVIEW_CITATION"

    else:
        status = "MANUAL_REVIEW_REQUIRED"

    return {
        "record_id": record.get("record_id"),
        "fault_category": record.get("fault_category"),
        "cause": cause,
        "claimed_chunks": ", ".join(claimed_ids),
        "valid_claimed_chunks": ", ".join(valid_claimed),
        "cause_in_claimed": cause_claimed,
        "remedy_in_claimed": remedy_claimed,
        "cause_on_page": cause_page,
        "remedy_on_page": remedy_page,
        "audit_status": status,
        "human_review": "pending",
    }


def main():

    print("\nMAINTiDOC — SOURCE VERIFICATION")

    records = load_records()

    # Direct Qdrant connection:
    # no embedding model needed for this audit.
    client = QdrantClient(
        url="http://localhost:6333"
    )

    chunks = load_chunks(client)

    print(f"Automatic records: {len(records)}")
    print(f"Indexed PDF chunks: {len(chunks)}")

    results = [
        verify_record(record, chunks)
        for record in records
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("SOURCE VERIFICATION RESULTS")
    print("=" * 65)

    for row in results:
        print(
            f"{row['record_id']} | "
            f"{row['audit_status']}"
        )

        print(
            f"  Cause in claimed chunks: "
            f"{row['cause_in_claimed']}"
        )

        print(
            f"  Remedy in claimed chunks: "
            f"{row['remedy_in_claimed']}"
        )

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    for status in [
        "TEXT_FOUND_IN_CLAIMED_CHUNKS",
        "TEXT_FOUND_ON_PAGE_REVIEW_CITATION",
        "MANUAL_REVIEW_REQUIRED",
        "SOURCE_REFERENCE_INVALID",
    ]:
        count = sum(
            row["audit_status"] == status
            for row in results
        )

        print(f"{status}: {count}")

    print(f"\nOutput: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
