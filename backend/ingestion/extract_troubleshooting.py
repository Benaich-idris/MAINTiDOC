
from pathlib import Path
import json
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "troubleshooting_abb.jsonl"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

TROUBLESHOOTING_DATA = {
    "motor_vibration": {
        "problem": "Motor vibrates",
        "entries": [
            ("Motor misaligned", "Realign."),
            ("Weak support", "Strengthen base."),
            ("Coupling out of balance", "Balance coupling."),
            (
                "Driven equipment unbalanced",
                "Rebalance driven equipment."
            ),
            ("Defective bearings", "Replace bearings."),
            ("Bearings not in line", "Repair motor."),
            ("Balancing weights shifted", "Rebalance rotor."),
        ]
    },

    "motor_overheating": {
        "problem": "Motor overheats while running",
        "entries": [
            ("Overload", "Reduce load."),
            (
                "Frame or ventilation openings full of dirt",
                "Open vent holes and check for continuous airflow."
            ),
            (
                "Motor may have one phase open",
                "Check that all leads and cables are well connected."
            ),
            (
                "Unbalanced terminal voltage",
                "Check for faulty leads, connections and transformers."
            ),
        ]
    }
}


def main():
    records = []

    for category, data in TROUBLESHOOTING_DATA.items():
        for index, (cause, action) in enumerate(
            data["entries"], start=1
        ):
            record = {
                "record_id": f"abb_{category}_{index:03d}",
                "document_id": "abb_low_voltage_motors",
                "equipment_family": "motors",
                "fault_category": category,
                "page_number": 26,
                "problem": data["problem"],
                "cause": cause,
                "corrective_action": action,
                "text": (
                    f"Problem: {data['problem']}. "
                    f"Possible cause: {cause}. "
                    f"Corrective action: {action}"
                )
            }

            records.append(record)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(f"Created {len(records)} troubleshooting records.")

    counts = Counter(
        record["fault_category"] for record in records
    )

    for category, count in counts.items():
        print(f"{category}: {count}")

    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
