
# ============================================================
# MAINTiDOC — AUTOMATIC QUERY REFORMULATION
# ============================================================

FAULT_DESCRIPTIONS = {
    "motor_vibration": (
        "electric motor excessive vibration"
    ),
    "motor_overheating": (
        "electric motor overheating"
    ),
    "pump_not_running": (
        "industrial pump does not start or run"
    ),
    "pump_low_performance": (
        "industrial pump reduced performance "
        "or insufficient water delivery"
    ),
    "pump_frequent_cycling": (
        "industrial pump frequent cycling"
    ),
}


def reformulate_query(question, fault_category):

    description = FAULT_DESCRIPTIONS.get(
        fault_category
    )

    if description is None:
        return question

    return (
        f"{description} troubleshooting: "
        "possible faults, causes and "
        "corrective actions"
    )


if __name__ == "__main__":

    examples = [
        (
            "Why is my ABB motor overheating?",
            "motor_overheating"
        ),
        (
            "Why won't my Grundfos CR pump start?",
            "pump_not_running"
        ),
        (
            "My pump keeps switching on and off.",
            "pump_frequent_cycling"
        ),
    ]

    for question, category in examples:

        print("\nOriginal:", question)
        print("Fault category:", category)

        rewritten = reformulate_query(
            question,
            category
        )

        print("Reformulated:", rewritten)
        print("-" * 60)
