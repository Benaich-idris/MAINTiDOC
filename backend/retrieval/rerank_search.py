
from sentence_transformers import CrossEncoder

from semantic_search import (
    initialize_search,
    semantic_search
)


RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
CANDIDATE_COUNT = 30
TOP_K = 5


def rerank_results(query, candidates, reranker):
    """Rerank retrieved passages using a cross-encoder."""

    if not candidates:
        return []

    pairs = [
        (query, (point.payload or {}).get("text", ""))
        for point in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=4,
        show_progress_bar=False
    )

    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return ranked[:TOP_K]


def display_comparison(candidates, ranked):

    print("\n--- ORIGINAL QDRANT TOP 5 ---")

    for index, point in enumerate(candidates[:5], 1):
        payload = point.payload or {}

        print(
            f"{index}. {payload.get('document_id')} "
            f"| Page {payload.get('page_number')} "
            f"| Score {point.score:.4f}"
        )

    print("\n--- RERANKED TOP 5 ---")

    for index, (point, score) in enumerate(ranked, 1):

        payload = point.payload or {}

        print("\n" + "=" * 70)

        print(f"RESULT #{index}")
        print(f"Reranker score: {float(score):.4f}")
        print(f"Original vector score: {point.score:.4f}")
        print(f"Document: {payload.get('document_id')}")
        print(f"Page: {payload.get('page_number')}")
        print(f"Chunk: {payload.get('chunk_id')}")

        print("\nText:")
        print(payload.get("text", ""))


def main():

    model, client = initialize_search()

    print("Loading multilingual reranker...")

    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512
    )

    print("Reranker ready.")

    while True:

        print("\nSelect equipment family:")
        print("1. Pumps")
        print("2. Motors")
        print("3. All equipment")

        choice = input("Choice: ").strip()

        if choice.lower() in {"exit", "quit"}:
            break

        families = {
            "1": "pumps",
            "2": "motors",
            "3": None
        }

        if choice not in families:
            print("Invalid choice.")
            continue

        query = input("Question: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            continue

        candidates = semantic_search(
            query=query,
            model=model,
            client=client,
            top_k=CANDIDATE_COUNT,
            equipment_family=families[choice]
        )

        ranked = rerank_results(
            query,
            candidates,
            reranker
        )

        display_comparison(candidates, ranked)


if __name__ == "__main__":
    main()
