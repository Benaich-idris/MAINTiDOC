
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "challenging_evaluation.csv"
)

# (question, equipment_family, fault_category,
#  expected_relevance, difficulty)

TEST_CASES = [
    # MOTOR VIBRATION — SUPPORTED
    ("What causes excessive vibration in an electric motor?",
     "motors", "motor_vibration", 1, "easy"),
    ("My electric motor shakes excessively. Why?",
     "motors", "motor_vibration", 1, "medium"),
    ("Can an unbalanced coupling cause motor vibration?",
     "motors", "motor_vibration", 1, "medium"),
    ("Could defective bearings explain motor vibration?",
     "motors", "motor_vibration", 1, "medium"),

    # MOTOR OVERHEATING — SUPPORTED
    ("Why is my electric motor overheating?",
     "motors", "motor_overheating", 1, "easy"),
    ("The motor becomes unusually hot during operation.",
     "motors", "motor_overheating", 1, "medium"),
    ("Can blocked ventilation openings overheat a motor?",
     "motors", "motor_overheating", 1, "medium"),
    ("Could unbalanced terminal voltage cause overheating?",
     "motors", "motor_overheating", 1, "medium"),

    # PUMP NOT RUNNING — SUPPORTED
    ("Why won't my Grundfos CR pump start?",
     "pumps", "pump_not_running", 1, "easy"),
    ("My pump refuses to turn on.",
     "pumps", "pump_not_running", 1, "medium"),
    ("Could a defective starter prevent a pump from running?",
     "pumps", "pump_not_running", 1, "medium"),
    ("Does a seized pump shaft prevent operation?",
     "pumps", "pump_not_running", 1, "medium"),

    # PUMP LOW PERFORMANCE — SUPPORTED
    ("Why does my Grundfos CR pump deliver very little water?",
     "pumps", "pump_low_performance", 1, "easy"),
    ("The pump is running but there is almost no flow.",
     "pumps", "pump_low_performance", 1, "medium"),
    ("Can a clogged impeller reduce pump performance?",
     "pumps", "pump_low_performance", 1, "medium"),
    ("Could incorrect rotation cause poor pump performance?",
     "pumps", "pump_low_performance", 1, "medium"),

    # PUMP FREQUENT CYCLING — SUPPORTED
    ("Why does my pump start and stop repeatedly?",
     "pumps", "pump_frequent_cycling", 1, "easy"),
    ("My pump switches on and off too often.",
     "pumps", "pump_frequent_cycling", 1, "medium"),
    ("Can a defective pressure switch cause frequent cycling?",
     "pumps", "pump_frequent_cycling", 1, "medium"),
    ("Could an undersized tank cause pump short cycling?",
     "pumps", "pump_frequent_cycling", 1, "medium"),

    # UNSUPPORTED TECHNICAL SPECIFICATIONS
    ("What oil viscosity should I use in a Grundfos CR gearbox?",
     "pumps", "pump_not_running", 0, "hard"),
    ("What is the exact weight of a Grundfos CR 10 pump?",
     "pumps", "pump_low_performance", 0, "hard"),
    ("What is the rated efficiency of an ABB motor?",
     "motors", "motor_overheating", 0, "hard"),
    ("What color should I paint an electric motor?",
     "motors", "motor_vibration", 0, "hard"),
    ("What is the price of a Grundfos CR pump?",
     "pumps", "pump_not_running", 0, "hard"),

    # FAULT CATEGORY MISMATCHES
    ("Why is my motor overheating?",
     "motors", "motor_vibration", 0, "hard"),
    ("Why is my motor vibrating excessively?",
     "motors", "motor_overheating", 0, "hard"),
    ("Why does my pump deliver almost no water?",
     "pumps", "pump_frequent_cycling", 0, "hard"),
    ("Why does my pump start and stop repeatedly?",
     "pumps", "pump_not_running", 0, "hard"),
    ("Why won't my pump start?",
     "pumps", "pump_low_performance", 0, "hard"),

    # EQUIPMENT MISMATCHES
    ("Why does my Grundfos pump vibrate?",
     "motors", "motor_vibration", 0, "hard"),
    ("Why won't my WEG motor start?",
     "pumps", "pump_not_running", 0, "hard"),
    ("Why is my ABB motor overheating?",
     "pumps", "pump_low_performance", 0, "hard"),
    ("Why does my Grundfos pump lose pressure?",
     "motors", "motor_overheating", 0, "hard"),

    # UNRELATED / AMBIGUOUS
    ("How do I install Python on Windows?",
     "motors", "motor_vibration", 0, "hard"),
    ("What is the weather forecast tomorrow?",
     "pumps", "pump_not_running", 0, "hard"),
    ("Can you write an email to my supervisor?",
     "motors", "motor_overheating", 0, "hard"),
    ("What are the electrical safety regulations in Morocco?",
     "pumps", "pump_low_performance", 0, "hard"),
    ("Which pump manufacturer has the best reputation?",
     "pumps", "pump_frequent_cycling", 0, "hard"),
    ("What is the meaning of artificial intelligence?",
     "motors", "motor_vibration", 0, "hard"),
]


def main():
    if len(TEST_CASES) != 40:
        raise ValueError(
            f"Expected 40 cases, found {len(TEST_CASES)}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for index, case in enumerate(TEST_CASES, start=1):
        question, family, category, expected, difficulty = case

        rows.append({
            "test_id": f"Q{index:03d}",
            "question": question,
            "equipment_family": family,
            "fault_category": category,
            "expected_relevance": expected,
            "difficulty": difficulty,
            "label_reviewed": 0,
        })

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(
        row["expected_relevance"]
        for row in rows
    )

    print("\nMAINTiDOC — CHALLENGING EVALUATION DATASET")
    print("=" * 55)
    print(f"Total questions: {len(rows)}")
    print(f"Expected supported: {counts[1]}")
    print(f"Expected unsupported: {counts[0]}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
