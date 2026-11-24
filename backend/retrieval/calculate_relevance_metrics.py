
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "record_relevance_evaluation.csv"
)


def main():
    with INPUT_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    for row in rows:
        label = row["human_relevant"].strip()

        if label not in {"0", "1"}:
            raise ValueError(
                f"Missing or invalid human label: "
                f"{row['test_id']} {row['citation']}"
            )

        expected = label == "1"

        decision = row["llm_accepted"].strip().lower()

        if decision not in {"true", "false"}:
            raise ValueError(
                f"Invalid LLM decision: {decision}"
            )

        predicted = decision == "true"

        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and expected:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (
        (tp + tn) / len(rows)
        if rows else 0.0
    )

    print("\n" + "=" * 55)
    print("MAINTiDOC — RECORD RELEVANCE EVALUATION")
    print("=" * 55)

    print(f"\nTotal evaluated records: {len(rows)}")

    print("\nConfusion matrix:")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Negatives:  {tn}")

    print("\nPerformance metrics:")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")
    print(f"Accuracy:  {accuracy:.2%}")


if __name__ == "__main__":
    main()
