
import csv
from pathlib import Path

from semantic_search import initialize_search
from hybrid_search import search_troubleshooting
from rag_answer import (
    build_evidence,
    check_evidence_relevance,
)


BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "record_relevance_evaluation.csv"
)

TEST_CASES = [
    {
        "id": "R01",
        "question": "Why won't my Grundfos CR pump start?",
        "family": "pumps",
        "category": "pump_not_running",
    },
    {
        "id": "R02",
        "question": (
            "What is the recommended oil viscosity "
            "for a Grundfos CR pump gearbox?"
        ),
        "family": "pumps",
        "category": "pump_not_running",
    },
    {
        "id": "R03",
        "question": (
            "What are the possible causes of "
            "electric motor overheating?"
        ),
        "family": "motors",
        "category": "motor_overheating",
    },
]


def main():
    model, client = initialize_search()
    rows = []

    for case in TEST_CASES:
        print("\n" + "=" * 65)
        print(f"TEST: {case['id']}")
        print(f"Question: {case['question']}")

        candidates = search_troubleshooting(
            query=case["question"],
            model=model,
            client=client,
            equipment_family=case["family"],
            fault_category=case["category"],
            top_k=20,
        )

        evidence = build_evidence(candidates)

        try:
            relevant, reason = check_evidence_relevance(
                case["question"],
                evidence
            )
        except Exception as error:
            print(f"Evaluation error: {error}")
            continue

        accepted_ids = {
            item["citation"]
            for item in relevant
        }

        print(f"\nCandidates: {len(evidence)}")
        print(f"Accepted: {len(relevant)}")
        print(f"Rejected: {len(evidence) - len(relevant)}")

        print(f"\nReason: {reason}")

        for item in evidence:
            accepted = (
                item["citation"] in accepted_ids
            )

            status = (
                "ACCEPTED" if accepted else "REJECTED"
            )

            print(
                f"\n{item['citation']} {status}"
            )
            print(f"Cause: {item['cause']}")
            print(
                f"Action: {item['corrective_action']}"
            )

            rows.append({
                "test_id": case["id"],
                "question": case["question"],
                "citation": item["citation"],
                "document": item["document"],
                "page": item["page"],
                "cause": item["cause"],
                "corrective_action": (
                    item["corrective_action"]
                ),
                "llm_accepted": accepted,
                "human_relevant": "",
            })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if rows:
        with OUTPUT_FILE.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

        print("\n" + "=" * 65)
        print(f"Saved {len(rows)} records to:")
        print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
