"""Two-paper comparison helpers."""

from __future__ import annotations

from .generator import generate_answer
from .retriever import PaperRetriever
from .utils import build_evidence_payload


COMPARISON_ASPECTS = {
    "Research problem": (
        "What research problem, motivation, or objective does the paper address?"
    ),
    "Method": "What method, model, algorithm, or system does the paper propose?",
    "Data/evaluation": (
        "What datasets, experiments, benchmarks, or metrics are used for evaluation?"
    ),
    "Main results": "What are the main results, findings, or performance improvements?",
    "Limitations": (
        "What limitations, failure cases, or future work does the paper discuss?"
    ),
}


def _paper_id_from_chunks(chunks: list[dict], fallback: str) -> str:
    """Return the first paper_id found in a chunk list."""
    for chunk in chunks:
        if chunk.get("paper_id"):
            return str(chunk["paper_id"])
    return fallback


def _summarize_aspect(question: str, chunks: list[dict]) -> str:
    """Use the answer generator to summarize a comparison aspect."""
    result = generate_answer(question, chunks, mode="compare")
    return result.get("answer", "Not enough evidence.")


def compare_papers(
    paper_a_chunks: list[dict],
    paper_b_chunks: list[dict],
    retriever: PaperRetriever,
) -> dict:
    """Compare two papers across standard research-paper dimensions.

    Args:
        paper_a_chunks: Chunks for the first paper.
        paper_b_chunks: Chunks for the second paper.
        retriever: Retriever that can index and search both papers.

    Returns:
        A dictionary containing a markdown table and evidence snippets.
    """
    paper_a_id = _paper_id_from_chunks(paper_a_chunks, "paper_a")
    paper_b_id = _paper_id_from_chunks(paper_b_chunks, "paper_b")
    retriever.add_documents(paper_a_chunks + paper_b_chunks)

    table_lines = [
        "| Aspect | Paper A | Paper B |",
        "|---|---|---|",
    ]
    evidence: dict[str, dict[str, list[dict]]] = {}

    for aspect, question in COMPARISON_ASPECTS.items():
        a_evidence = retriever.retrieve(question, top_k=3, paper_id=paper_a_id)
        b_evidence = retriever.retrieve(question, top_k=3, paper_id=paper_b_id)
        a_summary = _summarize_aspect(question, a_evidence)
        b_summary = _summarize_aspect(question, b_evidence)
        table_lines.append(
            f"| {aspect} | {a_summary.replace('|', '/')} | {b_summary.replace('|', '/')} |"
        )
        evidence[aspect] = {
            "paper_a": build_evidence_payload(a_evidence, max_chars=450),
            "paper_b": build_evidence_payload(b_evidence, max_chars=450),
        }

    return {
        "paper_a_id": paper_a_id,
        "paper_b_id": paper_b_id,
        "markdown_table": "\n".join(table_lines),
        "evidence": evidence,
    }
