
from pathlib import Path
import json
import uuid

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed"
    / "chunks" / "text_chunks.jsonl"
)

COLLECTION_NAME = "maintidoc_documents"
MODEL_NAME = "BAAI/bge-m3"

VECTOR_SIZE = 1024
BATCH_SIZE = 8


def load_chunks():
    """Load the text chunks from JSONL."""

    chunks = []

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def main():

    print("Loading document chunks...")
    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks.")

    print("\nLoading BGE-M3 model...")

    model = SentenceTransformer(MODEL_NAME)

    print(f"Model running on: {model.device}")

    print("\nConnecting to Qdrant...")

    client = QdrantClient(
        url="http://localhost:6333",
        timeout=60
    )

    # Create collection only if it does not exist.
    if not client.collection_exists(COLLECTION_NAME):

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print("Qdrant collection created.")

    else:
        print("Collection already exists.")

        info = client.get_collection(COLLECTION_NAME)
        config = info.config.params.vectors

        if (
            config.size != VECTOR_SIZE
            or config.distance != models.Distance.COSINE
        ):
            raise ValueError(
                "Existing collection has incompatible "
                "vector settings."
            )

    print("\nGenerating embeddings and indexing...")

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [chunk["text"] for chunk in batch]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        points = []

        for chunk, vector in zip(batch, embeddings):

            # Stable UUID avoids duplicate records on reruns.
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    chunk["chunk_id"]
                )
            )

            payload = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "equipment_family": chunk["equipment_family"],
                "page_number": chunk["page_number"],
                "source_file": chunk["source_file"],
                "block_ids": chunk["block_ids"],
                "text": chunk["text"]
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print(
            f"Indexed {min(start + BATCH_SIZE, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    print("\nIndexing completed!")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total stored points: {count}")


if __name__ == "__main__":
    main()
