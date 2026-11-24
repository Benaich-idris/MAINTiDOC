
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parents[2]

DOCUMENTS_DIR = BASE_DIR / "data" / "processed" / "documents"
CHUNKS_DIR = BASE_DIR / "data" / "processed" / "chunks"

CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def build_page_text(text_blocks):
    """
    Combine text blocks while recording their
    character positions and original block IDs.
    """
    parts = []
    spans = []
    position = 0

    for block in text_blocks:
        text = block.get("text", "").strip()

        if not text:
            continue

        if parts:
            parts.append("\n\n")
            position += 2

        start = position
        parts.append(text)
        position += len(text)

        spans.append({
            "block_id": block["block_id"],
            "start": start,
            "end": position
        })

    return "".join(parts), spans


def split_page(text, spans):
    """
    Split page text into overlapping chunks.
    Keep links to the original text blocks.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        # Prefer ending at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start + CHUNK_SIZE // 2:
                end = boundary + 1

        chunk_text = text[start:end].strip()

        if chunk_text:
            block_ids = [
                span["block_id"]
                for span in spans
                if span["start"] < end
                and span["end"] > start
            ]

            chunks.append({
                "text": chunk_text,
                "block_ids": block_ids
            })

        if end >= len(text):
            break

        # Move forward while retaining overlap.
        start = max(
            end - CHUNK_OVERLAP,
            start + 1
        )

    return chunks


def chunk_document(json_path):
    """Create page-aware chunks for one manual."""

    with json_path.open("r", encoding="utf-8") as file:
        document = json.load(file)

    document_id = document["document_id"]
    equipment_family = document["equipment_family"]

    results = []

    for page in document["pages"]:
        page_number = page["page_number"]

        text, spans = build_page_text(
            page["text_blocks"]
        )

        if not text.strip():
            continue

        page_chunks = split_page(text, spans)

        for index, chunk in enumerate(page_chunks, start=1):
            results.append({
                "chunk_id": (
                    f"{document_id}_p{page_number}_c{index}"
                ),
                "document_id": document_id,
                "equipment_family": equipment_family,
                "page_number": page_number,
                "chunk_index": index,
                "text": chunk["text"],
                "block_ids": chunk["block_ids"],
                "source_file": document["source_file"]
            })

    print(
        f"{document_id}: "
        f"{len(results)} chunks created"
    )

    return results


def main():
    json_files = sorted(DOCUMENTS_DIR.glob("*.json"))

    if not json_files:
        print("No extracted documents found.")
        return

    all_chunks = []
    failed = []

    for json_path in json_files:
        try:
            all_chunks.extend(
                chunk_document(json_path)
            )
        except Exception as error:
            failed.append(json_path.name)
            print(
                f"Error processing {json_path.name}: {error}"
            )

    if failed:
        print("\nChunking incomplete. Failed documents:")
        for filename in failed:
            print(f"  - {filename}")
        return

    output_file = CHUNKS_DIR / "text_chunks.jsonl"

    with output_file.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False)
                + "\n"
            )

    print("\nChunking completed!")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()
