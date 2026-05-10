"""PDF loading utilities."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from .utils import safe_paper_id


def load_pdf(path: str) -> list[dict]:
    """Extract text from a PDF file page by page.

    Args:
        path: Path to a PDF file.

    Returns:
        A list of page dictionaries with paper_id, page, and text fields. Bad
        PDFs return an empty list so callers can show a helpful message.
    """
    pdf_path = Path(path)
    paper_id = safe_paper_id(pdf_path.name)
    if not pdf_path.exists() or not pdf_path.is_file():
        return []

    try:
        reader = PdfReader(str(pdf_path))
    except Exception:
        return []

    pages: list[dict] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"paper_id": paper_id, "page": index, "text": text.strip()})
    return pages
