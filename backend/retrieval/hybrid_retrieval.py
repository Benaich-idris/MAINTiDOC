
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer

from semantic_search import (
    initialize_search,
    semantic_search,
)

COLLECTION_NAME = "maintidoc_documents"

QUERY = (
    "What are the possible causes of excessive "
    "vibration in an electric motor?"
)

EQUIPMENT_FAMILY = "motors"

TOP_K = 10
CANDIDATE_COUNT = 30
RRF_K = 60


# ============================================================
# LOAD DOCUMENT CHUNKS
# ============================================================

def load_document_chunks(client, equipment_family=None):
    print("\nLoading document chunks from Qdrant...")

    records = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}

            if (
                equipment_family is not None
                and payload.get("equipment_family")
                != equipment_family
            ):
                continue

            text = payload.get("text", "")

            if not text.strip():
                continue

            records.append({
                "id": str(point.id),
                "payload": payload,
                "text": text,
            })

        if offset is None:
            break

    print(f"Loaded {len(records)} matching chunks.")

    return records


# ============================================================
# LEXICAL RETRIEVAL — TF-IDF
# ============================================================

def lexical_search(query, records, top_k=30):
    if not records:
        return []

    texts = [record["text"] for record in records]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    document_matrix = vectorizer.fit_transform(texts)

    query_vector = vectorizer.transform([query])

    # TF-IDF vectors are L2 normalized by default.
    scores = (
        document_matrix @ query_vector.T
    ).toarray().ravel()

    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices:
        score = float(scores[index])

        if score <= 0:
            break

        record = records[index]

        results.append({
            "id": record["id"],
            "payload": record["payload"],
            "score": score,
        })

        if len(results) >= top_k:
            break

    return results


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(dense, lexical):
    fused_scores = defaultdict(float)
    documents = {}

    for ranking in (dense, lexical):
        for rank, item in enumerate(ranking, start=1):
            point_id = item["id"]

            fused_scores[point_id] += (
                1.0 / (RRF_K + rank)
            )

            documents[point_id] = item

    fused_results = []

    for point_id, score in fused_scores.items():
        fused_results.append({
            "id": point_id,
            "payload": documents[point_id]["payload"],
            "score": score,
        })

    fused_results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return fused_results


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(title, results):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for rank, item in enumerate(
        results[:TOP_K], start=1
    ):
        payload = item["payload"]

        print(
            f"\n{rank}. {payload.get('chunk_id')}"
        )
        print(f"Score: {item['score']:.4f}")
        print(
            f"Source: {payload.get('document_id')}"
        )
        print(
            f"Page: {payload.get('page_number')}"
        )


def find_abb_rank(results):
    matches = []

    for rank, item in enumerate(results, start=1):
        payload = item["payload"]

        if (
            payload.get("document_id")
            == "abb_low_voltage_motors"
            and str(payload.get("page_number")) == "26"
        ):
            matches.append(
                (rank, payload.get("chunk_id"))
            )

    return matches


# ============================================================
# MAIN
# ============================================================

def main():
    model, client = initialize_search()

    print(f"\nQuestion: {QUERY}")

    # Dense retrieval
    print("\nRunning dense retrieval...")

    dense_points = semantic_search(
        query=QUERY,
        model=model,
        client=client,
        top_k=CANDIDATE_COUNT,
        equipment_family=EQUIPMENT_FAMILY,
    )

    dense_results = [
        {
            "id": str(point.id),
            "payload": point.payload or {},
            "score": float(point.score),
        }
        for point in dense_points
    ]

    # Lexical retrieval
    records = load_document_chunks(
        client,
        equipment_family=EQUIPMENT_FAMILY,
    )

    print("\nRunning lexical retrieval...")

    lexical_results = lexical_search(
        QUERY,
        records,
        top_k=CANDIDATE_COUNT,
    )

    # Rank fusion
    print("\nCombining rankings using RRF...")

    hybrid_results = reciprocal_rank_fusion(
        dense_results,
        lexical_results,
    )

    display_results(
        "DENSE RETRIEVAL — BGE-M3",
        dense_results,
    )

    display_results(
        "LEXICAL RETRIEVAL — TF-IDF",
        lexical_results,
    )

    display_results(
        "HYBRID RETRIEVAL — RRF",
        hybrid_results,
    )

    # Inspect known relevant ABB table
    print("\n" + "=" * 70)
    print("ABB TROUBLESHOOTING TABLE — PAGE 26")
    print("=" * 70)

    for name, results in [
        ("Dense", dense_results),
        ("Lexical", lexical_results),
        ("Hybrid", hybrid_results),
    ]:
        matches = find_abb_rank(results)

        print(f"\n{name}:")
        print(matches if matches else "Not retrieved")

    print("\nComparison completed.")


if __name__ == "__main__":
    main()
