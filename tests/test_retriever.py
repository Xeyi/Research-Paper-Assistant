"""Tests for the local paper retriever."""

from src.retriever import PaperRetriever


def test_retriever_returns_relevant_chunk_first() -> None:
    """TF-IDF retrieval should rank the most relevant chunk first."""
    chunks = [
        {
            "chunk_id": "a",
            "paper_id": "p1",
            "page": 1,
            "text": "The method uses retrieval augmented generation with evidence.",
        },
        {
            "chunk_id": "b",
            "paper_id": "p1",
            "page": 2,
            "text": "The conclusion discusses unrelated deployment concerns.",
        },
    ]
    retriever = PaperRetriever()
    retriever.add_documents(chunks)
    results = retriever.retrieve("What method uses retrieval evidence?", top_k=1)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "a"
    assert results[0]["score"] > 0


def test_retriever_filters_by_paper_id() -> None:
    """Retrieval should support filtering to one paper."""
    chunks = [
        {"chunk_id": "a", "paper_id": "p1", "page": 1, "text": "Graph neural networks."},
        {"chunk_id": "b", "paper_id": "p2", "page": 1, "text": "Transformer retrieval systems."},
    ]
    retriever = PaperRetriever()
    retriever.add_documents(chunks)
    results = retriever.retrieve("retrieval transformer", top_k=2, paper_id="p2")
    assert results
    assert all(result["paper_id"] == "p2" for result in results)


def test_empty_retriever_returns_no_results() -> None:
    """An empty retriever should fail gracefully."""
    retriever = PaperRetriever()
    assert retriever.retrieve("anything") == []
