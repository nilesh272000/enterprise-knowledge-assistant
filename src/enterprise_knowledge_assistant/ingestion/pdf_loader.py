
from pathlib import Path
from typing import TypedDict

import pymupdf


class ExtractedPage(TypedDict):
    """Represents text extracted from one PDF page."""

    text: str
    metadata: dict[str, str | int | bool]


def extract_pdf_pages(
    pdf_path: str | Path,
) -> list[ExtractedPage]:
    """
    Extract text from a PDF, one page at a time.

    Args:
        pdf_path: Path to the input PDF document.

    Returns:
        A list of dictionaries containing page text
        and source metadata.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the path is invalid or not a PDF.
    """

    # 1. Convert the supplied path to a Path object.
    pdf_path = Path(pdf_path)

    # 2. Validate that the file exists.
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # 3. Validate that the path points to a file.
    if not pdf_path.is_file():
        raise ValueError(
            f"Expected a PDF file, got: {pdf_path}"
        )

    # 4. Validate the file extension.
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a PDF file, got: {pdf_path.name}"
        )

    extracted_pages: list[ExtractedPage] = []

    # 5. Open the PDF safely.
    with pymupdf.open(pdf_path) as pdf:

        # 6. Reject documents with no pages.
        if pdf.page_count == 0:
            raise ValueError("The PDF contains no pages.")

        # 7. Iterate over all PDF pages.
        for page_number, page in enumerate(pdf, start=1):

            # 8. Extract text from the current page.
            page_text = page.get_text(
                "text",
                sort=True
            ).strip()

            # 9. Create a structured page record.
            page_data: ExtractedPage = {
                "text": page_text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number,
                    "is_empty": not bool(page_text),
                },
            }

            # 10. Store the extracted page.
            extracted_pages.append(page_data)

    # 11. Return all extracted pages.
    return extracted_pages
