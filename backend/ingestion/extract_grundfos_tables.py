
from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parents[2]

PDF_PATH = (
    BASE_DIR / "data" / "raw"
    / "pumps" / "grundfos_cr_manual.pdf"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "annotations"
    / "grundfos_troubleshooting_raw.txt"
)

PAGES = [30, 31, 32]


def main():

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    document = pymupdf.open(PDF_PATH)

    extracted_sections = []

    for page_number in PAGES:

        page = document[page_number - 1]

        text = page.get_text(
            "text",
            sort=True
        )

        section = (
            "\n" + "=" * 80 + "\n"
            f"PDF PAGE {page_number}\n"
            + "=" * 80 + "\n\n"
            + text
        )

        extracted_sections.append(section)

        print(
            f"Extracted page {page_number}: "
            f"{len(text)} characters"
        )

    OUTPUT_PATH.write_text(
        "\n".join(extracted_sections),
        encoding="utf-8"
    )

    document.close()

    print("\nExtraction completed!")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
