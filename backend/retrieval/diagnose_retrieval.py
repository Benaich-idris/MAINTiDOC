
from semantic_search import initialize_search, semantic_search

QUERY = (
    "What are the possible causes of excessive "
    "vibration in an electric motor?"
)


def main():
    model, client = initialize_search()

    # Retrieve the top 100 motor-related candidates.
    results = semantic_search(
        query=QUERY,
        model=model,
        client=client,
        top_k=100,
        equipment_family="motors"
    )

    print(f"\nRetrieved {len(results)} candidates")

    print("\n--- TOP 10 RESULTS ---")

    for rank, point in enumerate(results[:10], start=1):
        payload = point.payload or {}

        print(
            f"{rank}. {payload.get('document_id')} "
            f"| Page {payload.get('page_number')} "
            f"| Score {point.score:.4f}"
        )

    print("\n--- ABB PAGE 26 RANKINGS ---")

    matches = []

    for rank, point in enumerate(results, start=1):
        payload = point.payload or {}

        if (
            payload.get("document_id")
            == "abb_low_voltage_motors"
            and payload.get("page_number") == 26
        ):
            matches.append((rank, point))

    if matches:
        for rank, point in matches:
            payload = point.payload or {}

            print(f"\nRank: {rank}")
            print(f"Score: {point.score:.4f}")
            print(f"Chunk: {payload.get('chunk_id')}")
            print("\nText preview:")
            print(payload.get("text", "")[:700])

    else:
        print("ABB page 26 was not found in the top 100.")

    print("\n--- DIAGNOSTIC SUMMARY ---")

    if not matches:
        print("Relevant ABB page missing from top 100.")
        print("Investigate retrieval and chunking.")
    elif min(rank for rank, _ in matches) > 30:
        print("ABB page appears outside top 30.")
        print("Candidate recall needs improvement.")
    else:
        print("ABB page is inside top 30.")
        print("Test whether the reranker promotes it.")


if __name__ == "__main__":
    main()
