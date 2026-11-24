
from semantic_search import (
    initialize_search,
    semantic_search,
)

from query_reformulation import reformulate_query


COLLECTION_NAME = "maintidoc_documents"


TEST_CASES = [
    {
        "question": (
            "What causes excessive vibration "
            "in an electric motor?"
        ),
        "category": "motor_vibration",
        "family": "motors",
    },
    {
        "question": (
            "Why won't my Grundfos CR pump start?"
        ),
        "category": "pump_not_running",
        "family": "pumps",
    },
]


def get_chunk_number(chunk_id):
    try:
        return int(chunk_id.rsplit("_c", 1)[1])
    except (ValueError, IndexError, TypeError):
        return 999999


def expand_page_context(client, point):
    """
    Recover all indexed chunks belonging to the
    same document and PDF page as a search result.

    This is page-level context expansion.
    """

    payload = point.payload or {}

    document_id = payload.get("document_id")
    page_number = payload.get("page_number")

    if document_id is None or page_number is None:
        return []

    matching_chunks = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for candidate in points:
            candidate_payload = candidate.payload or {}

            if (
                candidate_payload.get("document_id")
                != document_id
            ):
                continue

            if (
                str(candidate_payload.get("page_number"))
                != str(page_number)
            ):
                continue

            matching_chunks.append({
                "document_id": document_id,
                "page_number": page_number,
                "chunk_id": candidate_payload.get(
                    "chunk_id", ""
                ),
                "text": candidate_payload.get(
                    "text", ""
                ),
            })

        if offset is None:
            break

    matching_chunks.sort(
        key=lambda item: get_chunk_number(
            item["chunk_id"]
        )
    )

    return matching_chunks


def build_expanded_context(chunks):
    """
    Preserve chunk boundaries and source metadata.

    Overlapping chunk text is kept for now.
    It should not be interpreted as independent
    evidence.
    """

    sections = []

    for chunk in chunks:
        header = (
            f"[CHUNK: {chunk['chunk_id']} | "
            f"PAGE: {chunk['page_number']}]"
        )

        sections.append(
            header + "\n" + chunk["text"]
        )

    return "\n\n".join(sections)


def run_test(case, model, client):

    question = case["question"]

    query = reformulate_query(
        question,
        case["category"]
    )

    print("\n" + "=" * 75)
    print("QUESTION:", question)
    print("REFORMULATED QUERY:", query)
    print("=" * 75)

    results = semantic_search(
        query=query,
        model=model,
        client=client,
        top_k=5,
        equipment_family=case["family"],
    )

    if not results:
        print("No documents retrieved.")
        return

    best_result = results[0]
    payload = best_result.payload or {}

    print("\n--- ORIGINAL TOP RESULT ---")

    print("Document:", payload.get("document_id"))
    print("Page:", payload.get("page_number"))
    print("Chunk:", payload.get("chunk_id"))

    expanded_chunks = expand_page_context(
        client,
        best_result
    )

    print("\n--- CONTEXT EXPANSION ---")
    print(
        "Number of chunks:",
        len(expanded_chunks)
    )

    for chunk in expanded_chunks:
        print("Included:", chunk["chunk_id"])

    expanded_text = build_expanded_context(
        expanded_chunks
    )

    print("\n--- EXPANDED PAGE CONTENT ---")
    print(expanded_text)


def main():

    print("\nMAINTiDOC — CONTEXT EXPANSION TEST")

    model, client = initialize_search()

    for case in TEST_CASES:
        run_test(
            case,
            model,
            client,
        )

    print("\nContext expansion completed.")


if __name__ == "__main__":
    main()
