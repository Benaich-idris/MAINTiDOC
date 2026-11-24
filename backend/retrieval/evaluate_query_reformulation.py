
from semantic_search import (
    initialize_search,
    semantic_search,
)

QUERIES = {
    "Original": (
        "What are the possible causes of excessive "
        "vibration in an electric motor?"
    ),
    "Troubleshooting": (
        "Electric motor vibration troubleshooting: "
        "possible faults, causes and corrective actions"
    ),
    "Diagnostic": (
        "Why does an industrial electric motor vibrate "
        "excessively and how can the problem be fixed?"
    ),
}

DOCUMENT_ID = "abb_low_voltage_motors"
PAGE_NUMBER = 26
TOP_K = 100


def evaluate_query(name, query, model, client):

    results = semantic_search(
        query=query,
        model=model,
        client=client,
        top_k=TOP_K,
        equipment_family="motors",
    )

    matches = []

    for rank, point in enumerate(results, start=1):
        payload = point.payload or {}

        if (
            payload.get("document_id") == DOCUMENT_ID
            and str(payload.get("page_number"))
            == str(PAGE_NUMBER)
        ):
            matches.append({
                "rank": rank,
                "chunk": payload.get("chunk_id"),
                "score": float(point.score),
            })

    print("\n" + "=" * 65)
    print(f"QUERY TYPE: {name}")
    print(f"Question: {query}")
    print("=" * 65)

    print("\nTOP 5 RETRIEVED CHUNKS")

    for rank, point in enumerate(results[:5], 1):
        payload = point.payload or {}

        print(
            f"{rank}. {payload.get('chunk_id')} "
            f"| Score: {point.score:.4f}"
        )

    print("\nABB PAGE 26 RANKINGS")

    if matches:
        for item in matches:
            print(
                f"Rank {item['rank']} | "
                f"{item['chunk']} | "
                f"Score: {item['score']:.4f}"
            )
    else:
        print("Not found in top 100.")

    return matches


def main():

    model, client = initialize_search()

    print("\nMAINTiDOC — QUERY REFORMULATION TEST")

    summary = {}

    for name, query in QUERIES.items():
        summary[name] = evaluate_query(
            name, query, model, client
        )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    for name, matches in summary.items():
        ranks = [
            item["rank"] for item in matches
            if item["chunk"]
            == "abb_low_voltage_motors_p26_c1"
        ]

        rank = min(ranks) if ranks else None

        print(
            f"{name}: "
            f"{rank if rank is not None else 'Not found'}"
        )


if __name__ == "__main__":
    main()
