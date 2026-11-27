import base64
import io
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import pymupdf
import psycopg
import torch

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# ============================================================
# MAINTiDOC — PDF IMAGE EXTRACTION + CLIP + PGVECTOR
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "pumps"
    / "grundfos_cr_manual.pdf"
)

OUTPUT_IMAGE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "pdf_images"
    / "grundfos_cr_manual"
)

DB_NAME = "maintidoc"
DB_USER = "maintidoc"
DB_HOST = "127.0.0.1"
DB_PORT = 5433
DB_TABLE = "maintidoc_pdf_images"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
VISION_MODEL = os.getenv("MAINTIDOC_VISION_MODEL", "qwen2.5vl:3b")

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_EMBED_DIM = 512

MIN_WIDTH = 200
MIN_HEIGHT = 200
MAX_IMAGES = 30  # safety limit for first experiment


def image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def generate_image_description(image_bytes: bytes, page_number: int, image_index: int) -> str:
    """
    Use qwen2.5vl:3b through Ollama to produce a short grounded description.
    """

    prompt = f"""
You are MAINTiDOC, an industrial maintenance assistant.

This image was extracted from a manufacturer PDF manual.
Describe only what is visibly present in the image.

Return a concise answer with:
1. image type (diagram, pump photo, exploded view, warning label, table-like visual, etc.)
2. visible equipment/components
3. visible labels/text if readable
4. why this image may be useful in a maintenance manual

Rules:
- Do not invent model numbers.
- Do not guess internal faults.
- Keep the answer short and factual.
"""

    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_to_base64(image_bytes)]
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("message", {}).get("content", "").strip()

    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        return f"[DESCRIPTION ERROR] Ollama HTTP {error.code}: {details}"

    except (URLError, TimeoutError) as error:
        return f"[DESCRIPTION ERROR] Cannot reach Ollama: {error}"

    except Exception as error:
        return f"[DESCRIPTION ERROR] Unexpected error: {error}"


def create_table_if_needed(conn):
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {DB_TABLE} (
                image_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                equipment_family TEXT NOT NULL,
                manufacturer TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                image_index INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                description TEXT,
                embedding VECTOR({CLIP_EMBED_DIM}) NOT NULL,
                metadata JSONB NOT NULL
            );
            """
        )

        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{DB_TABLE}_document_id
            ON {DB_TABLE} (document_id);
            """
        )

        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{DB_TABLE}_page_number
            ON {DB_TABLE} (page_number);
            """
        )

    conn.commit()


def clear_existing_document_rows(conn, document_id: str):
    with conn.cursor() as cur:
        cur.execute(
            f"DELETE FROM {DB_TABLE} WHERE document_id = %s;",
            (document_id,)
        )
    conn.commit()


def insert_record(
    conn,
    image_id: str,
    document_id: str,
    equipment_family: str,
    manufacturer: str,
    page_number: int,
    image_index: int,
    image_path: str,
    width: int,
    height: int,
    description: str,
    embedding,
    metadata: dict,
):
    vector_str = "[" + ",".join(f"{float(x):.8f}" for x in embedding) + "]"

    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO {DB_TABLE} (
                image_id,
                document_id,
                equipment_family,
                manufacturer,
                page_number,
                image_index,
                image_path,
                width,
                height,
                description,
                embedding,
                metadata
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s
            );
            """,
            (
                image_id,
                document_id,
                equipment_family,
                manufacturer,
                page_number,
                image_index,
                image_path,
                width,
                height,
                description,
                vector_str,
                json.dumps(metadata),
            ),
        )
    conn.commit()


def main():
    print("\n" + "=" * 65)
    print("MAINTiDOC — PDF IMAGE INDEXING WITH CLIP + PGVECTOR")
    print("=" * 65)

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    password = os.getenv("MAINTIDOC_PG_PASSWORD")
    if not password:
        raise RuntimeError("Set MAINTIDOC_PG_PASSWORD first.")

    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\nLoading CLIP model...")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    model.eval()

    print("\nConnecting to PostgreSQL...")
    conn = psycopg.connect(
        dbname=DB_NAME,
        user=DB_USER,
        password=password,
        host=DB_HOST,
        port=DB_PORT,
    )

    create_table_if_needed(conn)
    clear_existing_document_rows(conn, "grundfos_cr_manual")

    print("\nOpening PDF...")
    doc = pymupdf.open(PDF_PATH)

    seen_xrefs = set()
    inserted = 0
    extracted = 0
    skipped_small = 0
    skipped_duplicates = 0

    print(f"Total pages: {len(doc)}")

    for page_idx in range(len(doc)):
        if inserted >= MAX_IMAGES:
            print(f"\nReached MAX_IMAGES={MAX_IMAGES}. Stopping early.")
            break

        page = doc[page_idx]
        page_number = page_idx + 1

        images = page.get_images(full=True)

        if not images:
            continue

        print(f"\nPage {page_number}: {len(images)} raw embedded images")

        for local_index, image_info in enumerate(images, start=1):
            if inserted >= MAX_IMAGES:
                break

            xref = image_info[0]

            if xref in seen_xrefs:
                skipped_duplicates += 1
                continue

            seen_xrefs.add(xref)

            try:
                extracted_image = doc.extract_image(xref)
                image_bytes = extracted_image["image"]
                ext = extracted_image["ext"]

                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                width, height = pil_image.size

                extracted += 1

                if width < MIN_WIDTH or height < MIN_HEIGHT:
                    skipped_small += 1
                    continue

                image_id = f"grundfos_cr_manual_p{page_number}_img{local_index}"
                file_name = f"{image_id}.{ext}"
                image_path = OUTPUT_IMAGE_DIR / file_name
                image_path.write_bytes(image_bytes)

                print(f"  Processing {image_id} | {width}x{height}")

                inputs = processor(images=pil_image, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.inference_mode():
                    outputs = model.get_image_features(**inputs)

                    # Transformers 5.x returns a structured object.
                    features = outputs.pooler_output

                    # Validate embedding dimension before storage.
                    if features.shape[-1] != CLIP_EMBED_DIM:
                        raise ValueError(
                            f"Unexpected CLIP dimension: {features.shape[-1]}"
                        )

                    # Normalize for cosine similarity search.
                    features = torch.nn.functional.normalize(
                        features,
                        p=2,
                        dim=-1
                    )

                embedding = features[0].detach().cpu().tolist()

                description = generate_image_description(
                    image_bytes=image_bytes,
                    page_number=page_number,
                    image_index=local_index,
                )

                metadata = {
                    "source_file": str(PDF_PATH),
                    "file_name": PDF_PATH.name,
                    "document_id": "grundfos_cr_manual",
                    "equipment_family": "pumps",
                    "manufacturer": "Grundfos",
                    "page_number": page_number,
                    "image_index": local_index,
                    "xref": xref,
                    "image_format": ext,
                    "width": width,
                    "height": height,
                }

                insert_record(
                    conn=conn,
                    image_id=image_id,
                    document_id="grundfos_cr_manual",
                    equipment_family="pumps",
                    manufacturer="Grundfos",
                    page_number=page_number,
                    image_index=local_index,
                    image_path=str(image_path),
                    width=width,
                    height=height,
                    description=description,
                    embedding=embedding,
                    metadata=metadata,
                )

                inserted += 1

            except Exception as error:
                print(f"  Skipped image on page {page_number}: {error}")

    print("\n" + "=" * 65)
    print("INDEXING SUMMARY")
    print("=" * 65)
    print(f"Raw extracted images: {extracted}")
    print(f"Inserted images:      {inserted}")
    print(f"Skipped small:        {skipped_small}")
    print(f"Skipped duplicates:   {skipped_duplicates}")
    print(f"Output folder:        {OUTPUT_IMAGE_DIR}")
    print(f"PGVector table:       {DB_TABLE}")

    print("\nSample stored records:")
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT image_id, page_number, width, height, description
            FROM {DB_TABLE}
            WHERE document_id = %s
            ORDER BY page_number, image_index
            LIMIT 5;
            """,
            ("grundfos_cr_manual",)
        )
        rows = cur.fetchall()

    for row in rows:
        print("\n--------------------------------------")
        print(f"Image ID: {row[0]}")
        print(f"Page:     {row[1]}")
        print(f"Size:     {row[2]}x{row[3]}")
        print(f"Desc:     {row[4][:400] if row[4] else '[no description]'}")

    conn.close()
    doc.close()

    if inserted == 0:
        raise RuntimeError(
            "No images were indexed. Review the errors above."
        )

    print(
        f"\nImage indexing completed successfully: "
        f"{inserted} images stored."
    )


if __name__ == "__main__":
    main()
