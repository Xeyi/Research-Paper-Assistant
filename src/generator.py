"""Answer and summary generation with optional OpenAI support."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from .utils import (
    build_evidence_payload,
    combine_chunk_text,
    estimate_openai_cost_usd,
    get_openai_model,
    has_openai_key,
    select_relevant_sentences,
    timed_operation,
)


WEAK_EVIDENCE_THRESHOLD = 0.015


def _openai_chat(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Call the OpenAI chat API and return text with telemetry."""
    model = get_openai_model()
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
    text = response.choices[0].message.content or ""
    cost = estimate_openai_cost_usd(user_prompt + system_prompt, text, model)
    return {
        "text": text.strip(),
        "latency_seconds": round(timer.elapsed, 3),
        "estimated_cost_usd": cost,
        "used_model": model,
    }


def _evidence_is_weak(evidence_chunks: list[dict]) -> bool:
    """Return whether retrieved evidence appears too weak to answer."""
    if not evidence_chunks:
        return True
    top_score = max(float(chunk.get("score", 0.0)) for chunk in evidence_chunks)
    return top_score < WEAK_EVIDENCE_THRESHOLD


def _fallback_answer(question: str, evidence_chunks: list[dict]) -> str:
    """Build an extractive answer from retrieved evidence."""
    if _evidence_is_weak(evidence_chunks):
        return (
            "The retrieved paper evidence is not strong enough to answer this "
            "question reliably. The paper may not provide enough evidence, or "
            "the question may need different wording."
        )

    sentences = select_relevant_sentences(question, evidence_chunks, max_sentences=4)
    if not sentences:
        return (
            "The paper contains related passages, but the fallback generator "
            "could not extract a precise answer. Review the evidence snippets "
            "below before drawing a conclusion."
        )
    return " ".join(sentences)


def generate_answer(
    question: str,
    evidence_chunks: list[dict],
    mode: str = "rag",
) -> dict:
    """Generate an evidence-supported answer to a paper question.

    Args:
        question: User question.
        evidence_chunks: Retrieved chunks that should ground the answer.
        mode: Generation mode label, usually "rag".

    Returns:
        A dictionary with answer, evidence, confidence note, and telemetry.
    """
    evidence = build_evidence_payload(evidence_chunks)
    context = combine_chunk_text(evidence_chunks, max_chars=12000)
    if has_openai_key() and context:
        system_prompt = (
            "You answer questions about research papers. Use only the provided "
            "evidence. If the evidence is insufficient, say so. Cite page "
            "numbers in prose when possible."
        )
        user_prompt = (
            f"Mode: {mode}\n\n"
            f"Question: {question}\n\n"
            f"Evidence:\n{context}\n\n"
            "Return a concise answer grounded only in the evidence."
        )
        try:
            result = _openai_chat(system_prompt, user_prompt)
            return {
                "answer": result["text"],
                "evidence": evidence,
                "confidence_note": "Generated with OpenAI using retrieved evidence only.",
                "latency_seconds": result["latency_seconds"],
                "estimated_cost_usd": result["estimated_cost_usd"],
                "used_model": result["used_model"],
            }
        except Exception as exc:
            fallback = _fallback_answer(question, evidence_chunks)
            return {
                "answer": fallback,
                "evidence": evidence,
                "confidence_note": f"OpenAI call failed; used fallback generator. Error: {exc}",
                "latency_seconds": 0.0,
                "estimated_cost_usd": 0.0,
                "used_model": "fallback",
            }

    with timed_operation() as timer:
        answer = _fallback_answer(question, evidence_chunks)
    return {
        "answer": answer,
        "evidence": evidence,
        "confidence_note": "Deterministic fallback answer based only on retrieved evidence.",
        "latency_seconds": round(timer.elapsed, 3),
        "estimated_cost_usd": 0.0,
        "used_model": "fallback",
    }


def _aspect_summary(aspect: str, chunks: list[dict]) -> str:
    """Extract a compact fallback summary for one aspect."""
    sentences = select_relevant_sentences(aspect, chunks, max_sentences=2)
    if not sentences:
        return "Not enough explicit evidence found in the extracted text."
    return " ".join(sentences)


def generate_summary(paper_id: str, chunks: list[dict]) -> dict:
    """Generate a structured summary for one paper."""
    selected_chunks = chunks[:3]
    keyword_aspects = {
        "Research problem": "problem motivation challenge objective research question",
        "Method": "method model approach architecture algorithm framework",
        "Data and evaluation": "dataset evaluation experiment benchmark metric",
        "Main results": "result performance improvement finding accuracy",
        "Limitations": "limitation future work failure threat validity",
    }
    for aspect_query in keyword_aspects.values():
        selected_chunks.extend(
            sorted(
                chunks,
                key=lambda chunk: sum(
                    1 for term in aspect_query.split() if term in chunk.get("text", "").lower()
                ),
                reverse=True,
            )[:2]
        )

    deduped: list[dict] = []
    seen: set[str] = set()
    for chunk in selected_chunks:
        chunk_id = chunk.get("chunk_id", "")
        if chunk_id and chunk_id not in seen:
            seen.add(chunk_id)
            deduped.append(chunk)

    context = combine_chunk_text(deduped, max_chars=14000)
    if has_openai_key() and context:
        system_prompt = (
            "You summarize research papers using only provided evidence. If an "
            "item is missing, write that the evidence is insufficient."
        )
        user_prompt = (
            f"Paper ID: {paper_id}\n\nEvidence:\n{context}\n\n"
            "Write a structured summary with these headings: Research problem, "
            "Method, Data and evaluation, Main results, Limitations."
        )
        try:
            result = _openai_chat(system_prompt, user_prompt)
            return {
                "summary": result["text"],
                "evidence": build_evidence_payload(deduped),
                "confidence_note": "Generated with OpenAI from selected paper evidence.",
                "latency_seconds": result["latency_seconds"],
                "estimated_cost_usd": result["estimated_cost_usd"],
                "used_model": result["used_model"],
            }
        except Exception as exc:
            note = f"OpenAI call failed; used fallback summary. Error: {exc}"
        else:
            note = ""
    else:
        note = "Deterministic fallback summary based only on extracted evidence."

    lines = [f"## Structured Summary: {paper_id}"]
    for label, query in keyword_aspects.items():
        lines.append(f"**{label}:** {_aspect_summary(query, deduped)}")
    return {
        "summary": "\n\n".join(lines),
        "evidence": build_evidence_payload(deduped),
        "confidence_note": note,
        "latency_seconds": 0.0,
        "estimated_cost_usd": 0.0,
        "used_model": "fallback",
    }
