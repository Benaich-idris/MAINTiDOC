
from semantic_search import initialize_search


TARGET_DOCUMENTS = {
    "grundfos_cr_manual": [30, 31],
    "abb_low_voltage_motors": [26],
}


def inspect_chunks(client):

    print("\nMAINTiDOC — TABLE CHUNK INSPECTION")

    offset = None
    matching_chunks = []

    while True:

        points, offset = client.scroll(
            collection_name="maintidoc_documents",
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:

            payload = point.payload or {}

            document = payload.get("document_id")
            page = payload.get("page_number")

            if document not in TARGET_DOCUMENTS:
                continue

            try:
                page = int(page)
            except (TypeError, ValueError):
                continue

            if page not in TARGET_DOCUMENTS[document]:
                continue

            matching_chunks.append({
                "document": document,
                "page": page,
                "chunk": payload.get("chunk_id", ""),
                "text": payload.get("text", ""),
            })

        if offset is None:
            break

    matching_chunks.sort(
        key=lambda x: (
            x["document"],
            x["page"],
            x["chunk"],
        )
    )

    for item in matching_chunks:

        print("\n" + "=" * 75)
        print("DOCUMENT:", item["document"])
        print("PAGE:", item["page"])
        print("CHUNK:", item["chunk"])
        print("=" * 75)

        print("\nFULL EXTRACTED TEXT:\n")
        print(item["text"])

    print("\n" + "=" * 75)
    print(f"Total matching chunks: {len(matching_chunks)}")
    print("Inspection completed.")


def main():

    # Initialize retrieval infrastructure.
    # The embedding model is not needed here, but
    # we reuse the existing connection setup.
    model, client = initialize_search()

    inspect_chunks(client)


if __name__ == "__main__":
    main()
