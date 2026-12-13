
from pathlib import Path
from statistics import mean

from enterprise_knowledge_assistant.ingestion.pdf_loader import (
    extract_pdf_pages,
)

from enterprise_knowledge_assistant.chunking.chunker import (
    chunk_pages,
)


# Locate the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input PDF.
PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "attention_is_all_you_need.pdf"
)

# Output file.
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunks_preview.txt"
)


def main() -> None:

    print("Starting document chunking...")

    # Step 1: Extract PDF pages.
    pages = extract_pdf_pages(PDF_PATH)

    print(f"Total PDF pages: {len(pages)}")

    # Step 2: Generate chunks.
    chunks = chunk_pages(
        pages=pages,
        chunk_size=1000,
        chunk_overlap=150,
    )

    if not chunks:
        print("No chunks were generated.")
        return

    print(f"Total chunks generated: {len(chunks)}")

    # Step 3: Calculate chunk lengths.
    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    print(
        f"Minimum chunk size: {min(chunk_lengths)}"
    )

    print(
        f"Maximum chunk size: {max(chunk_lengths)}"
    )

    print(
        f"Average chunk size: {mean(chunk_lengths):.2f}"
    )

    # Step 4: Prepare readable output.
    output_parts = []

    for chunk in chunks:

        metadata = chunk.metadata

        output_parts.append(
            f"\n\n{'=' * 60}\n"
            f"CHUNK INDEX: {metadata['chunk_index']}\n"
            f"SOURCE: {metadata['source']}\n"
            f"PAGE: {metadata['page']}\n"
            f"START INDEX: {metadata.get('start_index')}\n"
            f"CHUNK LENGTH: {len(chunk.page_content)}\n"
            f"{'=' * 60}\n"
        )

        output_parts.append(chunk.page_content)

    # Step 5: Save all chunks.
    OUTPUT_PATH.write_text(
        "".join(output_parts),
        encoding="utf-8",
    )

    print(f"\nChunk output saved to: {OUTPUT_PATH}")

    # Step 6: Display first three chunks.
    print("\nFirst three chunk previews:\n")

    for chunk in chunks[:3]:

        print("-" * 60)

        print("Metadata:", chunk.metadata)

        print("Content:")

        print(chunk.page_content[:500])

        print("-" * 60)


if __name__ == "__main__":
    main()
