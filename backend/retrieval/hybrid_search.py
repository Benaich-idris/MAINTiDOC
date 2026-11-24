
from qdrant_client import models

from semantic_search import (
    initialize_search,
    semantic_search
)


TROUBLESHOOTING_COLLECTION = "maintidoc_troubleshooting"


def search_troubleshooting(
    query,
    model,
    client,
    equipment_family=None,
    fault_category=None,
    top_k=5
):
    # Fail closed: no fault category, no structured advice.
    if fault_category is None:
        return []

    if not client.collection_exists(TROUBLESHOOTING_COLLECTION):
        return []

    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    conditions = [
        models.FieldCondition(
            key="fault_category",
            match=models.MatchValue(value=fault_category)
        )
    ]

    if equipment_family:
        conditions.append(
            models.FieldCondition(
                key="equipment_family",
                match=models.MatchValue(value=equipment_family)
            )
        )

    query_filter = models.Filter(must=conditions)

    response = client.query_points(
        collection_name=TROUBLESHOOTING_COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    )

    return response.points


def display_document_results(results):

    print("\n--- TECHNICAL DOCUMENTATION ---")

    if not results:
        print("No documents found.")
        return

    for index, point in enumerate(results, 1):
        payload = point.payload or {}

        print(f"\nRESULT #{index}")
        print(f"Score: {point.score:.4f}")
        print(f"Document: {payload.get('document_id')}")
        print(f"Page: {payload.get('page_number')}")
        print(f"Text: {payload.get('text', '')[:500]}")
        print("-" * 60)


def display_troubleshooting_results(results):

    print("\n--- STRUCTURED TROUBLESHOOTING ---")

    if not results:
        print("No matching structured troubleshooting records.")
        return

    for index, point in enumerate(results, 1):
        payload = point.payload or {}

        print(f"\nRESULT #{index}")
        print(f"Score: {point.score:.4f}")
        print(f"Problem: {payload.get('problem')}")
        print(f"Cause: {payload.get('cause')}")
        print(
            "Corrective action: "
            f"{payload.get('corrective_action')}"
        )
        print(
            f"Source: {payload.get('document_id')}, "
            f"page {payload.get('page_number')}"
        )
        print("-" * 60)


def main():

    model, client = initialize_search()

    equipment_options = {
        "1": "pumps",
        "2": "motors",
        "3": None
    }

    fault_options = {
        "1": "motor_vibration",
        "2": "motor_overheating",
        "3": "pump_not_running",
        "4": "pump_low_performance",
        "5": "pump_frequent_cycling",
        "6": None
    }

    print("\nMAINTiDOC — Fault-Aware Retrieval")

    while True:

        print("\nSelect equipment family:")
        print("1. Pumps")
        print("2. Motors")
        print("3. All equipment")

        choice = input("Equipment: ").strip()

        if choice.lower() in {"exit", "quit"}:
            break

        if choice not in equipment_options:
            print("Invalid equipment selection.")
            continue

        equipment_family = equipment_options[choice]

        print("\nSelect fault category:")
        print("1. Motor vibration")
        print("2. Motor overheating")
        print("3. Pump not running")
        print("4. Pump low performance")
        print("5. Pump frequent cycling")
        print("6. Unknown / General question")

        fault_choice = input("Fault: ").strip()

        if fault_choice.lower() in {"exit", "quit"}:
            break

        if fault_choice not in fault_options:
            print("Invalid fault selection.")
            continue

        fault_category = fault_options[fault_choice]

        query = input("\nEnter your question: ").strip()

        if query.lower() in {"exit", "quit"}:
            break

        if not query:
            continue

        documents = semantic_search(
            query=query,
            model=model,
            client=client,
            top_k=5,
            equipment_family=equipment_family
        )

        troubleshooting = search_troubleshooting(
            query=query,
            model=model,
            client=client,
            equipment_family=equipment_family,
            fault_category=fault_category,
            top_k=5
        )

        display_document_results(documents)
        display_troubleshooting_results(troubleshooting)


if __name__ == "__main__":
    main()
