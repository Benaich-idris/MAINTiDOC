
from semantic_search import (
    initialize_search,
    semantic_search,
)

from query_reformulation import reformulate_query


TEST_CASES = [
    {
        "question": (
            "What causes excessive vibration "
            "in an electric motor?"
        ),
        "category": "motor_vibration",
        "family": "motors",
    },
    {
        "question": (
            "Why won't my Grundfos CR pump start?"
        ),
        "category": "pump_not_running",
        "family": "pumps",
    },
]


def inspect_evidence(model, client, case):

    question = case["question"]

    query = reformulate_query(
        question,
        case["category"]
    )

    print("\n" + "=" * 70)
    print("ORIGINAL QUESTION:", question)
    print("REFORMULATED QUERY:", query)
    print("=" * 70)

    results = semantic_search(
        query=query,
        model=model,
        client=client,
        top_k=3,
        equipment_family=case["family"],
    )

    for rank, point in enumerate(results, 1):

        payload = point.payload or {}

        print("\n" + "-" * 70)
        print(f"RESULT #{rank}")
        print("-" * 70)

        print(
            "Document:",
            payload.get("document_id")
        )

        print(
            "Page:",
            payload.get("page_number")
        )

        print(
            "Chunk:",
            payload.get("chunk_id")
        )

        print(
            "Similarity:",
            round(float(point.score), 4)
        )

        print("\nEXTRACTED TEXT:\n")

        content = payload.get("text", "")

        print(
            content[:2000]
            if content
            else "[No text available]"
        )

        if len(content) > 2000:
            print("\n[Text truncated]")


def main():

    print("\nMAINTiDOC — PDF EVIDENCE INSPECTION")

    model, client = initialize_search()

    for case in TEST_CASES:
        inspect_evidence(
            model,
            client,
            case
        )

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
