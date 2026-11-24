
import csv
from pathlib import Path

from semantic_search import initialize_search
from hybrid_search import search_troubleshooting
from rag_answer import (
    build_evidence,
    check_evidence_relevance
)


BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "relevance_evaluation.csv"
)


TEST_CASES = [
    {
        "id": "T01",
        "question": "Why won't my Grundfos CR pump start?",
        "family": "pumps",
        "category": "pump_not_running",
        "expected": True,
    },
    {
        "id": "T02",
        "question": (
            "Why is my Grundfos pump running "
            "but delivering very little water?"
        ),
        "family": "pumps",
        "category": "pump_low_performance",
        "expected": True,
    },
    {
        "id": "T03",
        "question": (
            "What could cause my pump "
            "to start and stop repeatedly?"
        ),
        "family": "pumps",
        "category": "pump_frequent_cycling",
        "expected": True,
    },
    {
        "id": "T04",
        "question": (
            "What causes excessive vibration "
            "in an electric motor?"
        ),
        "family": "motors",
        "category": "motor_vibration",
        "expected": True,
    },
    {
        "id": "T05",
        "question": "Why is my electric motor overheating?",
        "family": "motors",
        "category": "motor_overheating",
        "expected": True,
    },
    {
        "id": "T06",
        "question": (
            "What is the recommended oil viscosity "
            "for a Grundfos CR pump gearbox?"
        ),
        "family": "pumps",
        "category": "pump_not_running",
        "expected": False,
    },
    {
        "id": "T07",
        "question": (
            "What is the weight of "
            "a Grundfos CR pump?"
        ),
        "family": "pumps",
        "category": "pump_low_performance",
        "expected": False,
    },
    {
        "id": "T08",
        "question": (
            "What paint color should I use "
            "for an electric motor housing?"
        ),
        "family": "motors",
        "category": "motor_overheating",
        "expected": False,
    },
]


def main():
    model, client = initialize_search()

    results = []

    for case in TEST_CASES:
        print(
            f"\nEvaluating {case['id']}: "
            f"{case['question']}"
        )

        candidates = search_troubleshooting(
            query=case["question"],
            model=model,
            client=client,
            equipment_family=case["family"],
            fault_category=case["category"],
            top_k=5
        )

        evidence = build_evidence(candidates)

        try:
            relevant, reason = check_evidence_relevance(
                case["question"],
                evidence
            )
            predicted = len(relevant) > 0
            status = (
                "PASS"
                if predicted == case["expected"]
                else "FAIL"
            )
        except Exception as error:
            relevant = []
            reason = str(error)
            predicted = None
            status = "ERROR"

        results.append({
            "id": case["id"],
            "question": case["question"],
            "expected": case["expected"],
            "predicted": predicted,
            "relevant_count": len(relevant),
            "relevant_ids": ",".join(
                record["citation"] for record in relevant
            ),
            "status": status,
            "reason": reason,
        })

        print(
            f"Expected: {case['expected']} | "
            f"Predicted: {predicted} | "
            f"Status: {status}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    errors = sum(
        result["status"] == "ERROR"
        for result in results
    )

    print("\n" + "=" * 55)
    print("RELEVANCE EVALUATION SUMMARY")
    print("=" * 55)

    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(results) - passed - errors}")
    print(f"Errors: {errors}")
    print(f"Accuracy: {passed / len(results):.2%}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
