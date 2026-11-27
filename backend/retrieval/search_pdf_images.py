
import os

import psycopg
import torch

from transformers import CLIPModel, CLIPProcessor


# ============================================================
# MAINTiDOC — TEXT-TO-IMAGE SEARCH USING CLIP + PGVECTOR
# ============================================================

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512

DB_TABLE = "maintidoc_pdf_images"


def initialize_clip():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nLoading CLIP on {device}...")

    processor = CLIPProcessor.from_pretrained(
        CLIP_MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        CLIP_MODEL_NAME
    ).to(device)

    model.eval()

    return processor, model, device


def embed_query(query, processor, model, device):

    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.get_text_features(**inputs)

        features = outputs.pooler_output

        features = torch.nn.functional.normalize(
            features,
            p=2,
            dim=-1,
        )

    vector = features[0].detach().cpu().tolist()

    if len(vector) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM} dimensions, "
            f"received {len(vector)}."
        )

    return vector


def search_images(
    query,
    processor,
    model,
    device,
    top_k=5,
):

    password = os.getenv("MAINTIDOC_PG_PASSWORD")

    if not password:
        raise RuntimeError(
            "MAINTIDOC_PG_PASSWORD is not configured."
        )

    query_vector = embed_query(
        query,
        processor,
        model,
        device,
    )

    vector_str = (
        "["
        + ",".join(str(value) for value in query_vector)
        + "]"
    )

    with psycopg.connect(
        dbname="maintidoc",
        user="maintidoc",
        password=password,
        host="127.0.0.1",
        port=5433,
    ) as conn:

        with conn.cursor() as cur:

            cur.execute(
                f"""
                SELECT
                    image_id,
                    document_id,
                    page_number,
                    image_path,
                    description,
                    1 - (
                        embedding <=> %s::vector
                    ) AS similarity
                FROM {DB_TABLE}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (
                    vector_str,
                    vector_str,
                    top_k,
                ),
            )

            rows = cur.fetchall()

    results = []

    for row in rows:
        results.append({
            "image_id": row[0],
            "document_id": row[1],
            "page_number": row[2],
            "image_path": row[3],
            "description": row[4],
            "similarity": float(row[5]),
        })

    return results


def main():

    print("\n" + "=" * 60)
    print("MAINTiDOC — MULTIMODAL IMAGE RETRIEVAL")
    print("=" * 60)

    processor, model, device = initialize_clip()

    queries = [
        "A photograph showing different industrial pumps",
        "A technical diagram showing valves and piping",
        "A diagram of a pump installation system",
    ]

    for query in queries:

        print("\n" + "=" * 60)
        print(f"QUERY: {query}")
        print("=" * 60)

        results = search_images(
            query=query,
            processor=processor,
            model=model,
            device=device,
            top_k=3,
        )

        if not results:
            print("No indexed images found.")
            continue

        for rank, result in enumerate(results, start=1):

            print(f"\n--- RESULT #{rank} ---")
            print(f"Image: {result['image_id']}")
            print(f"Page: {result['page_number']}")
            print(
                f"Similarity: {result['similarity']:.4f}"
            )
            print(f"Path: {result['image_path']}")
            print(
                f"Description:\n{result['description']}"
            )


if __name__ == "__main__":
    main()

