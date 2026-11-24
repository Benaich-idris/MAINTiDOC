
from pathlib import Path
import json
import hashlib

import pymupdf


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DOCUMENTS_DIR = PROCESSED_DIR / "documents"
IMAGES_DIR = PROCESSED_DIR / "images"

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf(pdf_path: Path):
    """Extract text blocks and embedded images from one PDF."""

    document_id = pdf_path.stem
    equipment_family = pdf_path.parent.name

    image_output_dir = IMAGES_DIR / document_id
    image_output_dir.mkdir(parents=True, exist_ok=True)

    extracted_document = {
        "document_id": document_id,
        "equipment_family": equipment_family,
        "source_file": str(pdf_path.relative_to(BASE_DIR)),
        "pages": []
    }

    image_cache = {}

    with pymupdf.open(pdf_path) as pdf:

        extracted_document["total_pages"] = len(pdf)
        extracted_document["metadata"] = pdf.metadata or {}

        for page_index, page in enumerate(pdf):

            page_number = page_index + 1

            page_data = {
                "page_number": page_number,
                "text_blocks": [],
                "images": []
            }

            # Extract text blocks with bounding boxes
            blocks = page.get_text("blocks", sort=True)

            for block_index, block in enumerate(blocks):

                # Text blocks have type 0
                if len(block) < 7 or block[6] != 0:
                    continue

                text = str(block[4]).strip()

                if not text:
                    continue

                page_data["text_blocks"].append({
                    "block_id": f"p{page_number}_b{block_index}",
                    "text": text,
                    "bbox": [
                        round(float(value), 2)
                        for value in block[:4]
                    ]
                })

            # Extract embedded raster images
            for image_index, image_info in enumerate(
                page.get_images(full=True)
            ):

                xref = image_info[0]

                if xref not in image_cache:

                    image_data = pdf.extract_image(xref)

                    if not image_data:
                        continue

                    image_bytes = image_data["image"]

                    image_hash = hashlib.sha256(
                        image_bytes
                    ).hexdigest()[:16]

                    extension = image_data["ext"]

                    filename = (
                        f"{document_id}_{image_hash}.{extension}"
                    )

                    image_path = image_output_dir / filename

                    if not image_path.exists():
                        image_path.write_bytes(image_bytes)

                    image_cache[xref] = filename

                filename = image_cache.get(xref)

                if filename is None:
                    continue

                page_data["images"].append({
                    "image_id": f"p{page_number}_img{image_index}",
                    "xref": xref,
                    "filename": filename,
                    "path": str(
                        (image_output_dir / filename)
                        .relative_to(BASE_DIR)
                    )
                })

            extracted_document["pages"].append(page_data)

            print(
                f"  Page {page_number}/{len(pdf)}",
                end="\r"
            )

    output_file = DOCUMENTS_DIR / f"{document_id}.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            extracted_document,
            file,
            ensure_ascii=False,
            indent=2
        )

    total_blocks = sum(
        len(page["text_blocks"])
        for page in extracted_document["pages"]
    )

    total_images = sum(
        len(page["images"])
        for page in extracted_document["pages"]
    )

    print(
        f"\nCompleted: {document_id}"
        f"\n  Pages: {extracted_document['total_pages']}"
        f"\n  Text blocks: {total_blocks}"
        f"\n  Image references: {total_images}"
        f"\n  Unique image objects: {len(image_cache)}"
        f"\n  Output: {output_file.name}\n"
    )


def main():

    pdf_files = sorted(RAW_DATA_DIR.rglob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDF documents.\n")

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        try:
            extract_pdf(pdf_path)
        except Exception as error:
            print(f"Failed: {pdf_path.name}: {error}")

    print("Document extraction completed.")


if __name__ == "__main__":
    main()
