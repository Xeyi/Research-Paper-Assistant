"""Tests for paragraph-aware chunking."""

from src.chunker import chunk_documents


def test_chunk_documents_preserves_metadata() -> None:
    """Chunking should preserve paper and page metadata."""
    pages = [
        {
            "paper_id": "demo",
            "page": 1,
            "text": "First paragraph about retrieval.\n\nSecond paragraph about evidence.",
        }
    ]
    chunks = chunk_documents(pages, chunk_size=80, overlap=10)
    assert chunks
    assert chunks[0]["paper_id"] == "demo"
    assert chunks[0]["page"] == 1
    assert chunks[0]["chunk_id"].startswith("demo_p1_c")


def test_chunk_documents_splits_long_text_with_overlap() -> None:
    """Long text should be split into multiple overlapping chunks."""
    repeated = " ".join(f"token{i}" for i in range(120))
    pages = [{"paper_id": "long", "page": 2, "text": repeated}]
    chunks = chunk_documents(pages, chunk_size=150, overlap=30)
    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 180 for chunk in chunks)
    first_tail = set(chunks[0]["text"].split()[-4:])
    second_words = set(chunks[1]["text"].split()[:8])
    assert first_tail & second_words


def test_chunk_documents_skips_empty_pages() -> None:
    """Empty pages should not create empty chunks."""
    pages = [{"paper_id": "empty", "page": 1, "text": "   "}]
    assert chunk_documents(pages) == []
