
from sentence_transformers import CrossEncoder

from semantic_search import (
    initialize_search,
    semantic_search
)

QUERY = (
    "What are the possible causes of excessive "
    "vibration in an electric motor?"
)

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"


def main():
    model, client = initialize_search()

    print("Loading reranker...")
    reranker = CrossEncoder(
        RERANKER_NAME,
        max_length=512
    )

    candidates = semantic_search(
        query=QUERY,
        model=model,
        client=client,
        top_k=50,
        equipment_family="motors"
    )

    pairs = [
        (QUERY, (point.payload or {}).get("text", ""))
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

    print("\n--- RERANKED TOP 10 ---")

    for rank, (point, score) in enumerate(
        ranked[:10], start=1
    ):
        payload = point.payload or {}

        print(
            f"{rank}. {payload.get('chunk_id')} "
            f"| Reranker: {float(score):.4f} "
            f"| Qdrant: {point.score:.4f}"
        )

    print("\n--- ABB PAGE 26 ---")

    for rank, (point, score) in enumerate(
        ranked, start=1
    ):
        payload = point.payload or {}

        if (
            payload.get("document_id")
            == "abb_low_voltage_motors"
            and payload.get("page_number") == 26
        ):
            print(
                f"Rank: {rank} | "
                f"Chunk: {payload.get('chunk_id')} | "
                f"Reranker score: {float(score):.4f}"
            )


if __name__ == "__main__":
    main()
