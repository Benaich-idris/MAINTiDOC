
import csv
import json
import re

from pathlib import Path
from difflib import SequenceMatcher


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "annotations"

AUTOMATIC_FILE = (
    DATA_DIR / "automatic_troubleshooting_extracted.jsonl"
)

CURATED_FILES = [
    DATA_DIR / "troubleshooting_abb.jsonl",
    DATA_DIR / "troubleshooting_grundfos.jsonl",
]

OUTPUT_FILE = (
    DATA_DIR / "extraction_quality_comparison.csv"
)

TARGET_CATEGORIES = {
    "motor_vibration",
    "pump_not_running",
}


# --------------------------------------------------
# LOAD JSONL
# --------------------------------------------------

def load_jsonl(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    records = []

    with path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file, start=1
        ):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path.name}, "
                    f"line {line_number}"
                ) from error

            if isinstance(record, dict):
                records.append(record)

    return records


# --------------------------------------------------
# NORMALIZATION AND SIMILARITY
# --------------------------------------------------

def normalize(text):

    text = str(text or "").lower()

    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text
    )

    return " ".join(text.split())


def similarity(text_a, text_b):

    return SequenceMatcher(
        None,
        normalize(text_a),
        normalize(text_b)
    ).ratio()


# --------------------------------------------------
# MATCH RECORDS
# --------------------------------------------------

def compare_records(automatic, curated):

    comparison = []

    for record in automatic:

        category = record.get("fault_category")
        family = record.get("equipment_family")

        candidates = [
            reference
            for reference in curated
            if (
                reference.get("fault_category")
                == category
                and reference.get("equipment_family")
                == family
            )
        ]

        best_match = None
        best_cause_score = -1.0

        for reference in candidates:

            score = similarity(
                record.get("cause", ""),
                reference.get("cause", "")
            )

            if score > best_cause_score:
                best_cause_score = score
                best_match = reference

        if best_match is None:
            comparison.append({
                "automatic_id": record.get("record_id"),
                "category": category,
                "automatic_cause": record.get("cause"),
                "curated_cause": "",
                "cause_similarity": 0,
                "automatic_remedy": record.get(
                    "corrective_action"
                ),
                "curated_remedy": "",
                "remedy_similarity": 0,
                "curated_id": "",
                "comparison_status": "NO_CANDIDATE",
                "human_review": "pending",
            })
            continue

        remedy_score = similarity(
            record.get("corrective_action", ""),
            best_match.get("corrective_action", "")
        )

        if (
            best_cause_score == 1.0
            and remedy_score == 1.0
        ):
            status = "EXACT_TEXT_MATCH"

        elif (
            best_cause_score >= 0.75
            and remedy_score >= 0.65
        ):
            status = "POSSIBLE_MATCH"

        else:
            status = "REVIEW_REQUIRED"

        comparison.append({
            "automatic_id": record.get("record_id"),
            "category": category,
            "automatic_cause": record.get("cause"),
            "curated_cause": best_match.get("cause"),
            "cause_similarity": round(
                best_cause_score, 3
            ),
            "automatic_remedy": record.get(
                "corrective_action"
            ),
            "curated_remedy": best_match.get(
                "corrective_action"
            ),
            "remedy_similarity": round(
                remedy_score, 3
            ),
            "curated_id": best_match.get("record_id"),
            "comparison_status": status,
            "human_review": "pending",
        })

    return comparison


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nMAINTiDOC — EXTRACTION QUALITY EVALUATION")

    automatic = load_jsonl(AUTOMATIC_FILE)

    curated = []

    for path in CURATED_FILES:
        curated.extend(load_jsonl(path))

    automatic = [
        record
        for record in automatic
        if record.get("fault_category")
        in TARGET_CATEGORIES
    ]

    curated = [
        record
        for record in curated
        if record.get("fault_category")
        in TARGET_CATEGORIES
    ]

    print(
        f"\nAutomatic records: {len(automatic)}"
    )
    print(
        f"Curated reference records: {len(curated)}"
    )

    comparison = compare_records(
        automatic, curated
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    if comparison:
        with OUTPUT_FILE.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(comparison[0].keys())
            )

            writer.writeheader()
            writer.writerows(comparison)

    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    for row in comparison:

        print(
            f"\n[{row['automatic_id']}] "
            f"{row['category']}"
        )

        print(
            f"Cause: {row['automatic_cause']}"
        )

        print(
            f"Closest curated cause: "
            f"{row['curated_cause']}"
        )

        print(
            f"Cause similarity: "
            f"{row['cause_similarity']:.3f}"
        )

        print(
            f"Remedy similarity: "
            f"{row['remedy_similarity']:.3f}"
        )

        print(
            f"Status: {row['comparison_status']}"
        )

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for status in [
        "EXACT_TEXT_MATCH",
        "POSSIBLE_MATCH",
        "REVIEW_REQUIRED",
        "NO_CANDIDATE",
    ]:

        count = sum(
            row["comparison_status"] == status
            for row in comparison
        )

        print(f"{status}: {count}")

    print(
        f"\nTotal compared: {len(comparison)}"
    )

    print(f"Results saved to: {OUTPUT_FILE}")

    print(
        "\nAll matches require human review "
        "before they can be considered verified."
    )


if __name__ == "__main__":
    main()
