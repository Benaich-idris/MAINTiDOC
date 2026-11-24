
from pathlib import Path
import csv
import pymupdf as fitz

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_pdf(pdf_path):
    """Inspect one technical PDF and return its metadata."""

    print(f"\nInspecting: {pdf_path.name}")

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        total_images = 0
        total_characters = 0
        scanned_pages = 0

        for page in doc:
            text = page.get_text("text")
            images = page.get_images(full=True)

            total_images += len(images)
            total_characters += len(text.strip())

            # Heuristic: pages with very little extractable text
            if len(text.strip()) < 50:
                scanned_pages += 1

        metadata = doc.metadata or {}

        result = {
            "filename": pdf_path.name,
            "equipment_family": pdf_path.parent.name,
            "total_pages": total_pages,
            "total_images": total_images,
            "total_characters": total_characters,
            "low_text_pages": scanned_pages,
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
        }

    print(f"Pages: {total_pages}")
    print(f"Image references: {total_images}")
    print(f"Characters: {total_characters}")
    print(f"Low-text pages: {scanned_pages}")

    return result


def main():
    pdf_files = sorted(RAW_DATA_DIR.rglob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw/")
        return

    results = []

    for pdf_path in pdf_files:
        try:
            results.append(inspect_pdf(pdf_path))
        except Exception as error:
            print(f"Error processing {pdf_path.name}: {error}")

    if not results:
        print("No PDF files were successfully inspected.")
        return

    output_file = OUTPUT_DIR / "pdf_inventory.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nInspection complete!")
    print(f"Report saved to: {output_file}")


if __name__ == "__main__":
    main()
