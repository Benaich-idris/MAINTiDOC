import os

import psycopg
import torch

from transformers import CLIPModel, CLIPProcessor


# ============================================================
# MAINTiDOC — TEXT-TO-IMAGE SEARCH USING CLIP + PGVECTOR
# Original manufacturer knowledge base only.
# Uploaded-document retrieval uses its own document-scoped tool.
# ============================================================

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512
DB_TABLE = "maintidoc_pdf_images"

# Explicit allowlist: do not select dynamically uploaded PDFs.
# Add other curated/manual document IDs here (or set the env var)
# when they have been indexed in the original knowledge base.
DEFAULT_CURATED_DOCUMENT_IDS = ("grundfos_cr_manual",)


def get_curated_document_ids():
    raw = os.getenv("MAINTIDOC_CURATED_IMAGE_DOCUMENT_IDS", "")
    ids = (
        [part.strip() for part in raw.split(",") if part.strip()]
        if raw.strip()
        else list(DEFAULT_CURATED_DOCUMENT_IDS)
    )
    if not ids:
        raise ValueError("No curated image document IDs configured.")
    return ids


def initialize_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading CLIP on {device}...")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    model.eval()
    return processor, model, device


def embed_query(query, processor, model, device):
    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model.get_text_features(**inputs)
        features = (
            outputs.pooler_output
            if hasattr(outputs, "pooler_output")
            else outputs
        )
        features = torch.nn.functional.normalize(features, p=2, dim=-1)

    vector = features[0].detach().cpu().tolist()
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM} dimensions, received {len(vector)}."
        )
    return vector


def search_images(query, processor, model, device, top_k=5):
    """Search *only* the original curated manufacturer image index.

    Documents uploaded through Streamlit have SHA-256 document IDs
    and are deliberately excluded by the explicit allowlist.
    """
    password = os.getenv("MAINTIDOC_PG_PASSWORD")
    if not password:
        raise RuntimeError("MAINTIDOC_PG_PASSWORD is not configured.")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    curated_ids = get_curated_document_ids()
    query_vector = embed_query(query, processor, model, device)
    vector_str = "[" + ",".join(str(value) for value in query_vector) + "]"

    with psycopg.connect(
        dbname=os.getenv("MAINTIDOC_PG_DB", "maintidoc"),
        user=os.getenv("MAINTIDOC_PG_USER", "maintidoc"),
        password=password,
        host=os.getenv("MAINTIDOC_PG_HOST", "127.0.0.1"),
        port=int(os.getenv("MAINTIDOC_PG_PORT", "5433")),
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
                    1 - (embedding <=> %s::vector) AS similarity
                FROM {DB_TABLE}
                WHERE document_id = ANY(%s::text[])
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (vector_str, curated_ids, vector_str, top_k),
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
    print("MAINTiDOC — CURATED MANUFACTURER IMAGE RETRIEVAL")
    print("=" * 60)
    print("Allowed document IDs:", get_curated_document_ids())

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
            print("No indexed curated images found.")
            continue
        for rank, result in enumerate(results, start=1):
            print(f"\n--- RESULT #{rank} ---")
            print(f"Image: {result['image_id']}")
            print(f"Document: {result['document_id']}")
            print(f"Page: {result['page_number']}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Path: {result['image_path']}")
            print(f"Description:\n{result['description']}")


if __name__ == "__main__":
    main()
