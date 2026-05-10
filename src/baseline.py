"""Prompt-only baseline for comparison with RAG."""

from __future__ import annotations

from openai import OpenAI

from .utils import (
    build_evidence_payload,
    estimate_openai_cost_usd,
    get_openai_model,
    has_openai_key,
    make_snippet,
    normalize_whitespace,
    select_relevant_sentences,
    timed_operation,
)


def _truncate_text(text: str, max_chars: int = 12000) -> str:
    """Truncate paper text for prompt-only context."""
    cleaned = normalize_whitespace(text)
    return cleaned[:max_chars]


def _fallback_baseline(question: str, paper_text: str) -> str:
    """Create a simple extractive baseline answer from raw paper text."""
    pseudo_chunk = {"text": _truncate_text(paper_text, max_chars=18000), "score": 0.0}
    sentences = select_relevant_sentences(question, [pseudo_chunk], max_sentences=3)
    if not sentences:
        return (
            "The prompt-only fallback did not find enough clear evidence in the "
            "truncated paper text to answer reliably."
        )
    return " ".join(sentences)


def baseline_answer(question: str, paper_text: str) -> dict:
    """Answer a question using a prompt-only baseline.

    Args:
        question: User question.
        paper_text: Full extracted paper text.

    Returns:
        A dictionary shaped similarly to the RAG answer result.
    """
    context = _truncate_text(paper_text)
    if has_openai_key() and context:
        model = get_openai_model()
        system_prompt = (
            "You answer questions about a research paper from a single truncated "
            "context. If the context is insufficient, say so."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Truncated paper context:\n{context}\n\n"
            "Answer using only this context."
        )
        try:
            client = OpenAI()
            with timed_operation() as timer:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                )
            answer = response.choices[0].message.content or ""
            cost = estimate_openai_cost_usd(system_prompt + user_prompt, answer, model)
            return {
                "answer": answer.strip(),
                "evidence": [
                    {
                        "chunk_id": "baseline_truncated_context",
                        "paper_id": "baseline",
                        "page": "",
                        "score": 0.0,
                        "text": make_snippet(context, max_chars=600),
                    }
                ],
                "confidence_note": "Prompt-only OpenAI baseline using truncated paper text.",
                "latency_seconds": round(timer.elapsed, 3),
                "estimated_cost_usd": cost,
                "used_model": model,
            }
        except Exception as exc:
            answer = _fallback_baseline(question, paper_text)
            return {
                "answer": answer,
                "evidence": build_evidence_payload(
                    [
                        {
                            "chunk_id": "baseline_context",
                            "paper_id": "baseline",
                            "page": "",
                            "text": context,
                        }
                    ]
                ),
                "confidence_note": (
                    "OpenAI baseline failed; used extractive fallback. "
                    f"Error: {exc}"
                ),
                "latency_seconds": 0.0,
                "estimated_cost_usd": 0.0,
                "used_model": "fallback",
            }

    with timed_operation() as timer:
        answer = _fallback_baseline(question, paper_text)
    return {
        "answer": answer,
        "evidence": build_evidence_payload(
            [
                {
                    "chunk_id": "baseline_context",
                    "paper_id": "baseline",
                    "page": "",
                    "text": context,
                }
            ]
        ),
        "confidence_note": "Prompt-only extractive fallback over truncated paper text.",
        "latency_seconds": round(timer.elapsed, 3),
        "estimated_cost_usd": 0.0,
        "used_model": "fallback",
    }
