
import csv
from pathlib import Path

from semantic_search import (
    initialize_search,
    semantic_search,
)

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "query_strategy_results.csv"
)

TOP_K = 50

TEST_CASES = [
    {
        "name": "Motor vibration",
        "family": "motors",
        "document": "abb_low_voltage_motors",
        "page": 26,
        "original": (
            "What are the possible causes of excessive "
            "vibration in an electric motor?"
        ),
        "reformulated": (
            "Electric motor vibration troubleshooting: "
            "possible faults, causes and corrective actions"
        ),
    },
    {
        "name": "Motor overheating",
        "family": "motors",
        "document": "abb_low_voltage_motors",
        "page": 26,
        "original": (
            "Why is my electric motor overheating?"
        ),
        "reformulated": (
            "Electric motor overheating troubleshooting: "
            "possible causes, faults and corrective actions"
        ),
    },
    {
        "name": "Pump not running",
        "family": "pumps",
        "document": "grundfos_cr_manual",
        "page": 30,
        "original": (
            "Why won't my Grundfos CR pump start?"
        ),
        "reformulated": (
            "Grundfos CR pump does not run troubleshooting: "
            "possible causes and remedies"
        ),
    },
    {
        "name": "Pump low performance",
        "family": "pumps",
        "document": "grundfos_cr_manual",
        "page": 31,
        "original": (
            "Why is my Grundfos CR pump running "
            "but delivering very little water?"
        ),
        "reformulated": (
            "Grundfos CR pump reduced performance "
            "or no water delivery: troubleshooting "
            "causes and remedies"
        ),
    },
    {
        "name": "Pump frequent cycling",
        "family": "pumps",
        "document": "grundfos_cr_manual",
        "page": 31,
        "original": (
            "Why does my Grundfos pump start "
            "and stop repeatedly?"
        ),
        "reformulated": (
            "Grundfos pump cycles too much: "
            "troubleshooting possible causes "
            "and remedies"
        ),
    },
]


def find_reference_rank(results, document, page):
    for rank, point in enumerate(results, start=1):
        payload = point.payload or {}

        if (
            payload.get("document_id") == document
            and str(payload.get("page_number")) == str(page)
        ):
            return rank

    return None


def run_search(query, family, model, client):
    return semantic_search(
        query=query,
        model=model,
        client=client,
        top_k=TOP_K,
        equipment_family=family,
    )


def main():
    model, client = initialize_search()

    rows = []

    for case in TEST_CASES:
        print("\n" + "=" * 65)
        print(f"TEST: {case['name']}")
        print("=" * 65)

        original_results = run_search(
            case["original"],
            case["family"],
            model,
            client,
        )

        reformulated_results = run_search(
            case["reformulated"],
            case["family"],
            model,
            client,
        )

        original_rank = find_reference_rank(
            original_results,
            case["document"],
            case["page"],
        )

        reformulated_rank = find_reference_rank(
            reformulated_results,
            case["document"],
            case["page"],
        )

        print(
            f"Original rank: "
            f"{original_rank or 'Not in top 50'}"
        )
        print(
            f"Reformulated rank: "
            f"{reformulated_rank or 'Not in top 50'}"
        )

        rows.append({
            "test": case["name"],
            "document": case["document"],
            "page": case["page"],
            "original_rank": original_rank,
            "reformulated_rank": reformulated_rank,
            "original_top5": (
                original_rank is not None
                and original_rank <= 5
            ),
            "reformulated_top5": (
                reformulated_rank is not None
                and reformulated_rank <= 5
            ),
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    original_hits = sum(
        row["original_top5"] for row in rows
    )

    reformulated_hits = sum(
        row["reformulated_top5"] for row in rows
    )

    print("\n" + "=" * 65)
    print("QUERY STRATEGY COMPARISON")
    print("=" * 65)

    print(f"Total questions: {len(rows)}")
    print(f"Original reference-page Hit@5: {original_hits}/5")
    print(
        "Reformulated reference-page Hit@5: "
        f"{reformulated_hits}/5"
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
