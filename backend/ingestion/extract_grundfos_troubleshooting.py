
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_FILE = (
    BASE_DIR / "data" / "annotations"
    / "troubleshooting_grundfos.jsonl"
)

# Curated and paraphrased from Grundfos CR manual,
# PDF pages 30-31. Verify against the original
# table layout before operational use.

TROUBLESHOOTING_DATA = {
    "pump_not_running": {
        "problem": "The pump does not run",
        "page": 30,
        "entries": [
            (
                "No power to motor",
                "Check voltage at the motor terminals "
                "and inspect the starter panel."
            ),
            (
                "Blown fuses or tripped circuit breaker",
                "Check the electrical installation "
                "and replace fuses or reset the breaker "
                "after investigating the cause."
            ),
            (
                "Motor starter overload protection tripped "
                "or damaged",
                "Inspect starter protection, reset or "
                "replace it, and check supply voltage."
            ),
            (
                "Starter does not energize",
                "Check the control circuit, fuses "
                "and holding coil."
            ),
            (
                "Defective control devices",
                "Inspect safety and pressure switches "
                "and replace defective components."
            ),
            (
                "Defective motor",
                "Test motor winding resistance and "
                "repair or replace a defective motor."
            ),
            (
                "Defective capacitor in single-phase motor",
                "Test the capacitor and replace it "
                "if defective."
            ),
            (
                "Pump blocked or seized",
                "With power isolated, inspect shaft "
                "rotation and coupling adjustment. "
                "Disassemble and repair if necessary."
            ),
        ],
    },

    "pump_low_performance": {
        "problem": (
            "The pump runs but has reduced performance "
            "or does not deliver water"
        ),
        "page": 31,
        "entries": [
            (
                "Wrong direction of rotation",
                "Check and correct motor wiring."
            ),
            (
                "Pump not primed or air-bound",
                "Stop the pump and perform the "
                "manufacturer's priming procedure."
            ),
            (
                "Clogged strainer or valves",
                "Inspect and clean the affected "
                "components, then reprime the pump."
            ),
            (
                "Excessive suction lift",
                "Check inlet pressure and reduce "
                "suction lift or inlet losses."
            ),
            (
                "Leaking inlet or outlet pipes",
                "Inspect pipework and fittings, "
                "repair leaks and tighten connections."
            ),
            (
                "Worn pump",
                "Measure shutoff head and compare "
                "with the pump performance curve."
            ),
            (
                "Clogged impeller or guide vane",
                "Inspect pump passageways and "
                "remove foreign material."
            ),
            (
                "Incorrect drain plug installed",
                "Replace with the correct drain plug."
            ),
            (
                "Improper coupling setting",
                "Check and reset the coupling."
            ),
        ],
    },

    "pump_frequent_cycling": {
        "problem": "Pump cycles too much",
        "page": 31,
        "entries": [
            (
                "Pressure switch incorrectly adjusted "
                "or defective",
                "Check switch operation and adjust "
                "or replace the switch."
            ),
            (
                "Level control incorrectly adjusted "
                "or defective",
                "Check level-control operation and "
                "adjust or replace the device."
            ),
            (
                "Insufficient tank air charge "
                "or tank and piping leaks",
                "Check tank air charge, diaphragm "
                "and piping for leaks."
            ),
            (
                "Tank too small",
                "Check tank capacity and replace "
                "with a correctly sized tank if needed."
            ),
            (
                "Oversized pump",
                "Measure operating head and compare "
                "with the pump performance curve."
            ),
        ],
    },
}


def main():
    records = []

    for category, data in TROUBLESHOOTING_DATA.items():

        for index, (cause, action) in enumerate(
            data["entries"], start=1
        ):

            record = {
                "record_id": (
                    f"grundfos_{category}_{index:03d}"
                ),
                "document_id": "grundfos_cr_manual",
                "manufacturer": "Grundfos",
                "equipment_family": "pumps",
                "fault_category": category,
                "page_number": data["page"],
                "problem": data["problem"],
                "cause": cause,
                "corrective_action": action,
                "text": (
                    f"Problem: {data['problem']}. "
                    f"Possible cause: {cause}. "
                    f"Corrective action: {action}"
                ),
            }

            records.append(record)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        for record in records:
            file.write(
                json.dumps(
                    record, ensure_ascii=False
                ) + "\n"
            )

    print(
        f"\nCreated {len(records)} "
        "Grundfos troubleshooting records."
    )

    counts = Counter(
        record["fault_category"]
        for record in records
    )

    for category, count in counts.items():
        print(f"{category}: {count}")

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
