
from pathlib import Path
from collections import Counter
import json
import uuid

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILES = [
    BASE_DIR / "data" / "annotations" / "troubleshooting_abb.jsonl",
    BASE_DIR / "data" / "annotations" / "troubleshooting_grundfos.jsonl",
]

COLLECTION_NAME = "maintidoc_troubleshooting"
MODEL_NAME = "BAAI/bge-m3"
QDRANT_URL = "http://localhost:6333"


def load_records():
    records = []

    for path in INPUT_FILES:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing troubleshooting file: {path}"
            )

        with path.open("r", encoding="utf-8") as file:
            current = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        print(f"{path.name}: {len(current)} records")
        records.extend(current)

    if not records:
        raise ValueError("No troubleshooting records found.")

    required_fields = [
        "record_id",
        "document_id",
        "equipment_family",
        "fault_category",
        "page_number",
        "problem",
        "cause",
        "corrective_action",
        "text",
    ]

    for record in records:
        missing = [
            field for field in required_fields
            if field not in record
        ]
        if missing:
            raise ValueError(
                f"Record {record.get('record_id')} "
                f"missing fields: {missing}"
            )

    ids = [record["record_id"] for record in records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate record IDs detected.")

    return records


def main():
    print("\nLoading troubleshooting datasets...")
    records = load_records()

    print(f"\nTotal records: {len(records)}")

    print("\nRecords by equipment family:")
    counts = Counter(
        record["equipment_family"] for record in records
    )

    for family, count in counts.items():
        print(f"  {family}: {count}")

    print("\nLoading BGE-M3...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [record["text"] for record in records]

    embeddings = model.encode(
        texts,
        batch_size=4,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    vector_size = model.get_sentence_embedding_dimension()

    print("\nConnecting to Qdrant...")
    client = QdrantClient(url=QDRANT_URL, timeout=60)

    # Rebuild only the experimental troubleshooting collection.
    # The main PDF collection is not modified.
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        print("Previous troubleshooting collection deleted.")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    points = []

    for record, embedding in zip(records, embeddings):
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                record["record_id"]
            )
        )

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=record
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    stored_count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    print("\n" + "=" * 50)
    print("INDEXING COMPLETED")
    print("=" * 50)
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total stored points: {stored_count}")

    if stored_count != len(records):
        raise RuntimeError(
            "Qdrant count does not match input records."
        )

    print("\nAll records indexed successfully.")


if __name__ == "__main__":
    main()
