"""Paragraph-aware document chunking."""

from __future__ import annotations

import re

from .utils import normalize_whitespace


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs, falling back to sentence-like blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [piece.strip() for piece in re.split(r"\n\s*\n", normalized) if piece.strip()]
    if len(paragraphs) > 1:
        return paragraphs
    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    if len(lines) > 1:
        return lines
    return [normalize_whitespace(text)] if normalize_whitespace(text) else []


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a long paragraph into word-boundary chunks with overlap."""
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        addition = len(word) + (1 if current else 0)
        if current and current_len + addition > chunk_size:
            chunk_text = " ".join(current)
            chunks.append(chunk_text)
            overlap_words: list[str] = []
            overlap_len = 0
            for previous_word in reversed(current):
                previous_addition = len(previous_word) + (1 if overlap_words else 0)
                if overlap_len + previous_addition > overlap:
                    break
                overlap_words.insert(0, previous_word)
                overlap_len += previous_addition
            current = overlap_words[:]
            current_len = len(" ".join(current))
        current.append(word)
        current_len += addition

    if current:
        chunks.append(" ".join(current))
    return chunks


def _overlap_tail(text: str, overlap: int) -> str:
    """Return a readable overlap tail from the previous chunk."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    if " " in tail:
        tail = tail.split(" ", 1)[1]
    return tail.strip()


def _make_chunk(page: dict, chunk_index: int, text: str) -> dict:
    """Create one normalized chunk dictionary."""
    paper_id = page.get("paper_id", "paper")
    page_number = int(page.get("page", 0) or 0)
    return {
        "chunk_id": f"{paper_id}_p{page_number}_c{chunk_index}",
        "paper_id": paper_id,
        "page": page_number,
        "text": normalize_whitespace(text),
    }


def chunk_documents(
    pages: list[dict],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[dict]:
    """Split page dictionaries into paragraph-aware overlapping chunks.

    Args:
        pages: Page dictionaries produced by src.pdf_loader.load_pdf.
        chunk_size: Approximate maximum chunk size in characters.
        overlap: Approximate character overlap between neighboring chunks.

    Returns:
        Chunk dictionaries preserving paper_id and page metadata.
    """
    chunks: list[dict] = []
    for page in pages:
        paragraphs = _split_paragraphs(page.get("text", ""))
        current = ""
        page_chunk_index = 1

        for paragraph in paragraphs:
            paragraph = normalize_whitespace(paragraph)
            if not paragraph:
                continue
            if len(paragraph) > chunk_size:
                if current:
                    chunks.append(_make_chunk(page, page_chunk_index, current))
                    page_chunk_index += 1
                    current = _overlap_tail(current, overlap)
                for piece in _split_long_text(paragraph, chunk_size, overlap):
                    chunks.append(_make_chunk(page, page_chunk_index, piece))
                    page_chunk_index += 1
                current = _overlap_tail(chunks[-1]["text"], overlap) if chunks else ""
                continue

            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                chunks.append(_make_chunk(page, page_chunk_index, current))
                page_chunk_index += 1
                tail = _overlap_tail(current, overlap)
                current = f"{tail}\n\n{paragraph}".strip() if tail else paragraph

        if current:
            chunks.append(_make_chunk(page, page_chunk_index, current))

    return [chunk for chunk in chunks if chunk.get("text")]
