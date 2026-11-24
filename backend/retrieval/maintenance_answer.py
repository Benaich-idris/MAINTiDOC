
from semantic_search import (
    initialize_search,
    semantic_search,
)

from hybrid_search import search_troubleshooting


FAULT_OPTIONS = {
    "1": ("motor_vibration", "motors"),
    "2": ("motor_overheating", "motors"),
    "3": ("pump_not_running", "pumps"),
    "4": ("pump_low_performance", "pumps"),
    "5": ("pump_frequent_cycling", "pumps"),
}


def generate_evidence_answer(
    query, troubleshooting, documents
):
    lines = [
        "\n" + "=" * 65,
        "MAINTiDOC — MAINTENANCE ASSISTANCE",
        "=" * 65,
        f"\nQuestion: {query}",
    ]

    if troubleshooting:
        problem = (
            troubleshooting[0].payload or {}
        ).get("problem", "Unknown")

        lines.append(
            f"\nIdentified problem category: {problem}"
        )

        lines.append(
            "\nPossible causes and corrective actions "
            "from manufacturer troubleshooting tables:"
        )

        for index, point in enumerate(
            troubleshooting, 1
        ):
            payload = point.payload or {}

            cause = payload.get("cause", "Unknown")
            action = payload.get(
                "corrective_action", "Not available"
            )

            source = payload.get(
                "document_id", "Unknown"
            )

            page = payload.get("page_number", "?")

            lines.extend([
                f"\n{index}. Possible cause: {cause}",
                f"   Manufacturer remedy: {action}",
                f"   Source: {source}, PDF page {page}",
            ])

    else:
        lines.append(
            "\nNo matching structured troubleshooting "
            "records are available for this fault."
        )

    lines.append("\n--- ADDITIONAL TECHNICAL REFERENCES ---")

    if documents:
        for index, point in enumerate(documents, 1):
            payload = point.payload or {}

            lines.append(
                f"\n[{index}] "
                f"{payload.get('document_id')} "
                f"— PDF page {payload.get('page_number')}"
            )
    else:
        lines.append(
            "No additional technical passages found."
        )

    lines.extend([
        "\n--- IMPORTANT ---",
        "These are possible causes, not a confirmed diagnosis.",
        "Follow the manufacturer's safety procedures.",
        "Electrical and mechanical maintenance must be "
        "performed by qualified personnel.",
        "Verify the exact equipment model before applying "
        "a corrective action.",
    ])

    return "\n".join(lines)


def main():
    model, client = initialize_search()

    print("\nMAINTiDOC — Maintenance Answer Generator")

    print("\nSelect a fault category:")
    print("1. Motor vibration")
    print("2. Motor overheating")
    print("3. Pump not running")
    print("4. Pump low performance")
    print("5. Pump frequent cycling")

    choice = input("\nFault: ").strip()

    if choice not in FAULT_OPTIONS:
        print("Invalid fault selection.")
        return

    fault_category, equipment_family = (
        FAULT_OPTIONS[choice]
    )

    query = input("\nYour question: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    documents = semantic_search(
        query=query,
        model=model,
        client=client,
        top_k=5,
        equipment_family=equipment_family,
    )

    troubleshooting = search_troubleshooting(
        query=query,
        model=model,
        client=client,
        equipment_family=equipment_family,
        fault_category=fault_category,
        top_k=5,
    )

    answer = generate_evidence_answer(
        query=query,
        troubleshooting=troubleshooting,
        documents=documents,
    )

    print(answer)


if __name__ == "__main__":
    main()
