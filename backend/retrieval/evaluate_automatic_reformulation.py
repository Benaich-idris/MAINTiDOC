
from semantic_search import (
    initialize_search,
    semantic_search
)

from query_reformulation import reformulate_query


TEST_CASES = [
    {
        "name": "Motor vibration",
        "question": (
            "What are the possible causes of excessive "
            "vibration in an electric motor?"
        ),
        "category": "motor_vibration",
        "family": "motors",
        "document": "abb_low_voltage_motors",
        "page": 26,
    },
    {
        "name": "Motor overheating",
        "question": "Why is my electric motor overheating?",
        "category": "motor_overheating",
        "family": "motors",
        "document": "abb_low_voltage_motors",
        "page": 26,
    },
    {
        "name": "Pump not running",
        "question": "Why won't my Grundfos CR pump start?",
        "category": "pump_not_running",
        "family": "pumps",
        "document": "grundfos_cr_manual",
        "page": 30,
    },
    {
        "name": "Pump low performance",
        "question": (
            "Why is my Grundfos CR pump running "
            "but delivering very little water?"
        ),
        "category": "pump_low_performance",
        "family": "pumps",
        "document": "grundfos_cr_manual",
        "page": 31,
    },
    {
        "name": "Pump frequent cycling",
        "question": (
            "Why does my Grundfos pump start "
            "and stop repeatedly?"
        ),
        "category": "pump_frequent_cycling",
        "family": "pumps",
        "document": "grundfos_cr_manual",
        "page": 31,
    },
]


def get_reference_rank(
    query, family, document, page, model, client
):
    results = semantic_search(
        query=query,
        model=model,
        client=client,
        top_k=50,
        equipment_family=family,
    )

    for rank, point in enumerate(results, 1):
        payload = point.payload or {}

        if (
            payload.get("document_id") == document
            and str(payload.get("page_number")) == str(page)
        ):
            return rank

    return None


def main():
    model, client = initialize_search()

    original_hits = 0
    automatic_hits = 0

    for case in TEST_CASES:

        rewritten = reformulate_query(
            case["question"],
            case["category"]
        )

        original_rank = get_reference_rank(
            case["question"],
            case["family"],
            case["document"],
            case["page"],
            model,
            client,
        )

        automatic_rank = get_reference_rank(
            rewritten,
            case["family"],
            case["document"],
            case["page"],
            model,
            client,
        )

        original_hits += (
            original_rank is not None
            and original_rank <= 5
        )

        automatic_hits += (
            automatic_rank is not None
            and automatic_rank <= 5
        )

        print("\n" + "=" * 65)
        print(case["name"])
        print(f"Automatic query: {rewritten}")
        print(f"Original rank: {original_rank}")
        print(f"Automatic rank: {automatic_rank}")

    print("\n" + "=" * 65)
    print("AUTOMATIC QUERY REFORMULATION RESULTS")
    print("=" * 65)

    print(
        f"Original Hit@5: "
        f"{original_hits}/{len(TEST_CASES)}"
    )

    print(
        f"Automatic Hit@5: "
        f"{automatic_hits}/{len(TEST_CASES)}"
    )


if __name__ == "__main__":
    main()
