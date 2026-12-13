
from pathlib import Path

from enterprise_knowledge_assistant.ingestion.pdf_loader import (
    extract_pdf_pages
)


# Locate the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define input and output paths.
PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "attention_is_all_you_need.pdf"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "extracted_text.txt"
)


def main() -> None:
    """Run PDF extraction and save the extracted text."""

    print("Starting PDF extraction...")

    # Extract page-level content.
    pages = extract_pdf_pages(PDF_PATH)

    print(f"Total pages: {len(pages)}")

    # Count pages containing extracted text.
    non_empty_pages = [
        page for page in pages
        if page["text"]
    ]

    print(f"Pages with text: {len(non_empty_pages)}")
    print(
        f"Empty or image-only pages: "
        f"{len(pages) - len(non_empty_pages)}"
    )

    # Prepare the output text.
    output_parts = []

    for page in pages:
        page_number = page["metadata"]["page"]

        output_parts.append(
            f"\n\n========== PAGE {page_number} ==========\n"
        )

        output_parts.append(page["text"])

    combined_text = "\n".join(output_parts)

    # Save the extracted text.
    OUTPUT_PATH.write_text(
        combined_text,
        encoding="utf-8"
    )

    print(f"Extracted text saved to: {OUTPUT_PATH}")

    # Display a preview of the first non-empty page.
    first_page = next(
        (page for page in pages if page["text"]),
        None
    )

    if first_page:
        print("\nFirst page preview:")
        print(first_page["text"][:1000])


if __name__ == "__main__":
    main()
