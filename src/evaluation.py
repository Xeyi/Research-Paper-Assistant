"""Simple baseline-vs-RAG evaluation helpers."""

from __future__ import annotations

from .baseline import baseline_answer
from .generator import generate_answer
from .retriever import PaperRetriever
from .utils import tokenize


DEFAULT_EVALUATION_QUESTIONS = [
    "What is the main research problem?",
    "What method does the paper propose?",
    "How does the paper evaluate the method?",
    "What are the main results?",
]


def _answer_terms(answer: str) -> set[str]:
    """Return keyword terms from an answer."""
    return tokenize(answer)


def _question_terms(question: str) -> set[str]:
    """Return keyword terms from a question."""
    return tokenize(question)


def score_answer(result: dict, question: str) -> dict:
    """Score one answer with a compact keyword-based rubric."""
    answer = result.get("answer", "")
    evidence = result.get("evidence", [])
    answer_terms = _answer_terms(answer)
    question_terms = _question_terms(question)
    overlap = len(answer_terms & question_terms)
    evidence_count = len([item for item in evidence if item.get("text")])
    unsupported_phrases = [
        "not strong enough",
        "not enough evidence",
        "could not extract",
        "insufficient",
    ]
    says_insufficient = any(phrase in answer.lower() for phrase in unsupported_phrases)

    groundedness = min(5, 2 + evidence_count) if evidence_count else 1
    evidence_support = min(5, evidence_count)
    completeness = min(5, 2 + overlap)
    if says_insufficient:
        completeness = min(completeness, 2)
    return {
        "groundedness": int(groundedness),
        "evidence_support": int(evidence_support),
        "completeness": int(completeness),
        "total": int(groundedness + evidence_support + completeness),
    }


def markdown_evaluation_table(rows: list[dict]) -> str:
    """Render evaluation rows as a markdown table."""
    lines = [
        "| Question | System | Groundedness | Evidence support | Completeness | "
        "Total | Latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        scores = row["scores"]
        lines.append(
            "| {question} | {system} | {groundedness} | {evidence_support} | "
            "{completeness} | {total} | {latency} |".format(
                question=row["question"].replace("|", "/"),
                system=row["system"],
                groundedness=scores["groundedness"],
                evidence_support=scores["evidence_support"],
                completeness=scores["completeness"],
                total=scores["total"],
                latency=row.get("latency_seconds", 0.0),
            )
        )
    return "\n".join(lines)


def evaluate_baseline_vs_rag(
    paper_text: str,
    retriever: PaperRetriever,
    questions: list[str] | None = None,
    top_k: int = 5,
) -> dict:
    """Compare prompt-only baseline answers against RAG answers."""
    questions = questions or DEFAULT_EVALUATION_QUESTIONS
    rows: list[dict] = []
    for question in questions:
        baseline = baseline_answer(question, paper_text)
        rag_evidence = retriever.retrieve(question, top_k=top_k)
        rag = generate_answer(question, rag_evidence, mode="rag")
        rows.append(
            {
                "question": question,
                "system": "Baseline",
                "answer": baseline["answer"],
                "scores": score_answer(baseline, question),
                "latency_seconds": baseline.get("latency_seconds", 0.0),
            }
        )
        rows.append(
            {
                "question": question,
                "system": "RAG",
                "answer": rag["answer"],
                "scores": score_answer(rag, question),
                "latency_seconds": rag.get("latency_seconds", 0.0),
            }
        )

    baseline_total = sum(row["scores"]["total"] for row in rows if row["system"] == "Baseline")
    rag_total = sum(row["scores"]["total"] for row in rows if row["system"] == "RAG")
    return {
        "rows": rows,
        "markdown_table": markdown_evaluation_table(rows),
        "summary": (
            f"Baseline total: {baseline_total}; RAG total: {rag_total}. "
            "Scores are heuristic and intended for a small course demo, not a full benchmark."
        ),
    }
