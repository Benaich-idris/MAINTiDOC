
import csv
import time
from pathlib import Path

from semantic_search import initialize_search
from hybrid_search import search_troubleshooting
from rag_answer import (
    build_evidence,
    check_evidence_relevance,
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    BASE_DIR / "data" / "annotations"
    / "challenging_evaluation.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "challenging_evaluation_results.csv"
)

TOP_K = 5


def load_dataset():
    with DATASET_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        cases = list(csv.DictReader(file))

    if not cases:
        raise ValueError("Evaluation dataset is empty.")

    return cases


def save_results(results):
    if not results:
        return

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


def calculate_metrics(results):
    tp = fp = tn = fn = 0
    errors = 0

    for row in results:
        if row["status"] == "ERROR":
            errors += 1
            continue

        expected = row["expected"] == 1
        predicted = row["predicted"] == 1

        if expected and predicted:
            tp += 1
        elif not expected and predicted:
            fp += 1
        elif expected and not predicted:
            fn += 1
        else:
            tn += 1

    evaluated = tp + fp + tn + fn

    accuracy = (
        (tp + tn) / evaluated
        if evaluated else 0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\n" + "=" * 60)
    print("MAINTiDOC — CHALLENGING EVALUATION")
    print("=" * 60)

    print(f"\nTests attempted: {len(results)}")
    print(f"Successfully evaluated: {evaluated}")
    print(f"Execution errors: {errors}")

    print("\nCONFUSION MATRIX")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"True Negatives:  {tn}")
    print(f"False Negatives: {fn}")

    print("\nPERFORMANCE METRICS")
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-score:  {f1:.2%}")

    if errors:
        print(
            "\nWarning: Metrics exclude execution errors. "
            "Inspect failed cases before interpreting results."
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")


def main():
    cases = load_dataset()

    print("\nInitializing BGE-M3 and Qdrant...")
    model, client = initialize_search()

    results = []

    print(
        f"\nStarting evaluation of {len(cases)} questions."
    )

    for index, case in enumerate(cases, start=1):
        test_id = case["test_id"]
        question = case["question"]

        expected = int(case["expected_relevance"])

        print("\n" + "-" * 60)
        print(f"TEST {index}/{len(cases)} — {test_id}")
        print(f"Question: {question}")

        start = time.perf_counter()

        predicted = None
        relevant_count = 0
        relevant_ids = ""
        reason = ""
        status = "ERROR"

        try:
            candidates = search_troubleshooting(
                query=question,
                model=model,
                client=client,
                equipment_family=case[
                    "equipment_family"
                ],
                fault_category=case[
                    "fault_category"
                ],
                top_k=TOP_K,
            )

            evidence = build_evidence(candidates)

            relevant, reason = (
                check_evidence_relevance(
                    question,
                    evidence
                )
            )

            relevant_count = len(relevant)

            relevant_ids = ",".join(
                item["citation"]
                for item in relevant
            )

            predicted = int(relevant_count > 0)

            status = (
                "PASS"
                if predicted == expected
                else "FAIL"
            )

        except Exception as error:
            reason = (
                f"{type(error).__name__}: {error}"
            )

        duration = time.perf_counter() - start

        row = {
            "test_id": test_id,
            "question": question,
            "equipment_family": case[
                "equipment_family"
            ],
            "fault_category": case[
                "fault_category"
            ],
            "difficulty": case["difficulty"],
            "label_reviewed": case.get(
                "label_reviewed", "0"
            ),
            "expected": expected,
            "predicted": predicted,
            "relevant_count": relevant_count,
            "relevant_ids": relevant_ids,
            "status": status,
            "duration_seconds": round(
                duration, 2
            ),
            "reason": reason,
        }

        results.append(row)

        # Save after every test so partial progress
        # is retained if execution is interrupted.
        save_results(results)

        print(
            f"Expected: {expected} | "
            f"Predicted: {predicted} | "
            f"Status: {status}"
        )
        print(f"Duration: {duration:.2f}s")

        if status == "FAIL":
            print(f"Reason: {reason}")

        if status == "ERROR":
            print(f"Error: {reason}")

    calculate_metrics(results)


if __name__ == "__main__":
    main()
