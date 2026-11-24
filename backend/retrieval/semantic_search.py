
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models


MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "maintidoc_documents"
QDRANT_URL = "http://localhost:6333"

TOP_K = 5


def initialize_search():
    """Load the embedding model and connect to Qdrant."""

    print("Loading BGE-M3 embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print(f"Model loaded on: {model.device}")

    client = QdrantClient(
        url=QDRANT_URL,
        timeout=30
    )

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found. "
            "Run index_documents.py first."
        )

    print("Connected to Qdrant successfully.\n")

    return model, client


def semantic_search(
    query,
    model,
    client,
    top_k=TOP_K,
    equipment_family=None
):
    """Retrieve relevant technical manual passages."""

    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    query_filter = None

    if equipment_family:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="equipment_family",
                    match=models.MatchValue(
                        value=equipment_family
                    )
                )
            ]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    )

    return results.points


def display_results(results):

    if not results:
        print("No matching documents found.")
        return

    print(f"\nFound {len(results)} results:\n")

    for index, result in enumerate(results, start=1):

        payload = result.payload or {}

        print("=" * 75)

        print(f"RESULT #{index}")
        print(f"Similarity score: {result.score:.4f}")

        print(
            f"Document: "
            f"{payload.get('document_id', 'Unknown')}"
        )

        print(
            f"Equipment family: "
            f"{payload.get('equipment_family', 'Unknown')}"
        )

        print(
            f"Page: "
            f"{payload.get('page_number', 'Unknown')}"
        )

        print(
            f"Chunk: "
            f"{payload.get('chunk_id', 'Unknown')}"
        )

        print("\nRetrieved text:\n")
        print(payload.get("text", ""))

        print()



def main():

    model, client = initialize_search()

    print("MAINTiDOC Semantic Search")
    print("Type 'exit' to quit.\n")

    while True:

        print("\nSelect equipment family:")
        print("1. Industrial pumps")
        print("2. Electric motors")
        print("3. All equipment")

        choice = input("Your choice (1/2/3): ").strip()

        if choice.lower() in {"exit", "quit"}:
            break

        family_mapping = {
            "1": "pumps",
            "2": "motors",
            "3": None
        }

        if choice not in family_mapping:
            print("Invalid selection. Try again.")
            continue

        equipment_family = family_mapping[choice]

        query = input("\nEnter your question: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            continue

        print("\nSearching technical manuals...")

        results = semantic_search(
            query=query,
            model=model,
            client=client,
            top_k=5,
            equipment_family=equipment_family
        )

        display_results(results)


if __name__ == "__main__":
    main()
