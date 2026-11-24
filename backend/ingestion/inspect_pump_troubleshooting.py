
from pathlib import Path
import fitz

BASE_DIR = Path(__file__).resolve().parents[2]

PDF_PATH = (
    BASE_DIR / "data" / "raw"
    / "pumps" / "grundfos_cr_manual.pdf"
)

KEYWORDS = [
    "troubleshooting",
    "fault finding",
    "fault",
    "remedy",
    "possible cause",
    "pump does not start",
    "pump does not run",
    "low pressure",
    "cavitation",
    "noise",
]


def main():
    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        return

    document = fitz.open(PDF_PATH)

    print(f"Document: {PDF_PATH.name}")
    print(f"Total pages: {len(document)}")

    matches = []

    for page_index, page in enumerate(document):
        text = page.get_text("text")
        text_lower = text.lower()

        found = [
            keyword
            for keyword in KEYWORDS
            if keyword in text_lower
        ]

        if found:
            matches.append((page_index + 1, found, text))

    print(f"\nPages with matching keywords: {len(matches)}")

    for page_number, found, text in matches:
        print("\n" + "=" * 70)
        print(f"PDF PAGE: {page_number}")
        print(f"KEYWORDS: {', '.join(found)}")

        lines = text.splitlines()

        relevant_positions = [
            index
            for index, line in enumerate(lines)
            if any(
                keyword in line.lower()
                for keyword in found
            )
        ]

        shown = set()

        for position in relevant_positions[:5]:
            start = max(0, position - 3)
            end = min(len(lines), position + 9)

            for index in range(start, end):
                if index not in shown:
                    print(lines[index])
                    shown.add(index)

            print("---")


if __name__ == "__main__":
    main()
