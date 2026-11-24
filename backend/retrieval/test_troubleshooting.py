
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


COLLECTION_NAME = "maintidoc_troubleshooting"

QUERY = (
    "What are the possible causes of excessive "
    "vibration in an electric motor?"
)


def main():

    print("Loading BGE-M3...")
    model = SentenceTransformer("BAAI/bge-m3")

    client = QdrantClient(
        url="http://localhost:6333"
    )

    query_vector = model.encode(
        QUERY,
        normalize_embeddings=True
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=7,
        with_payload=True
    ).points

    print(f"\nQuestion: {QUERY}")
    print(f"\nFound {len(results)} results:")

    for rank, point in enumerate(results, 1):

        payload = point.payload or {}

        print("\n" + "=" * 65)
        print(f"RESULT #{rank}")
        print(f"Similarity: {point.score:.4f}")
        print(f"Problem: {payload.get('problem')}")
        print(f"Cause: {payload.get('cause')}")
        print(
            "Corrective action: "
            f"{payload.get('corrective_action')}"
        )
        print(
            f"Source: {payload.get('document_id')}, "
            f"page {payload.get('page_number')}"
        )


if __name__ == "__main__":
    main()
