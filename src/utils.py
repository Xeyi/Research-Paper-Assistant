"""Shared utilities for the Research Paper Assistant."""

from __future__ import annotations

import os
import re
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generator, Iterable

from dotenv import load_dotenv


load_dotenv()


@dataclass
class TimerResult:
    """Simple container for timing measurements."""

    start: float = 0.0
    end: float = 0.0

    @property
    def elapsed(self) -> float:
        """Return the elapsed time in seconds."""
        return max(0.0, self.end - self.start)


@contextmanager
def timed_operation() -> Generator[TimerResult, None, None]:
    """Measure the runtime of a block of code."""
    result = TimerResult(start=time.perf_counter())
    try:
        yield result
    finally:
        result.end = time.perf_counter()


def has_openai_key() -> bool:
    """Return whether an OpenAI API key is available in the environment."""
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def get_openai_model() -> str:
    """Return the configured OpenAI model name."""
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving readable text."""
    normalized = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", normalized).strip()


def split_sentences(text: str) -> list[str]:
    """Split text into simple sentence-like units."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    return [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", cleaned) if piece.strip()]


def tokenize(text: str) -> set[str]:
    """Return lowercase keyword tokens for rough lexical matching."""
    stop_words = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "paper",
        "study",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
    }
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text.lower())
    return {token for token in tokens if token not in stop_words}


def select_relevant_sentences(
    query: str,
    evidence_chunks: Iterable[dict],
    max_sentences: int = 4,
) -> list[str]:
    """Select evidence sentences with the strongest lexical overlap."""
    query_terms = tokenize(query)
    scored: list[tuple[float, str]] = []
    for chunk in evidence_chunks:
        for sentence in split_sentences(chunk.get("text", "")):
            sentence_terms = tokenize(sentence)
            if not sentence_terms:
                continue
            overlap = len(query_terms & sentence_terms)
            coverage = overlap / max(1, len(query_terms))
            score_bonus = float(chunk.get("score", 0.0)) * 0.15
            scored.append((coverage + score_bonus, sentence))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    seen: set[str] = set()
    for score, sentence in scored:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        if score <= 0 and selected:
            continue
        seen.add(normalized)
        selected.append(sentence)
        if len(selected) >= max_sentences:
            break
    return selected


def make_snippet(text: str, max_chars: int = 500) -> str:
    """Return a compact snippet that is safe to display in the UI or CLI."""
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def build_evidence_payload(chunks: Iterable[dict], max_chars: int = 600) -> list[dict]:
    """Convert retrieved chunks into serializable evidence snippets."""
    evidence: list[dict] = []
    for chunk in chunks:
        evidence.append(
            {
                "chunk_id": chunk.get("chunk_id", ""),
                "paper_id": chunk.get("paper_id", ""),
                "page": chunk.get("page", ""),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "text": make_snippet(chunk.get("text", ""), max_chars=max_chars),
            }
        )
    return evidence


def approximate_token_count(text: str) -> int:
    """Estimate token count using a rough characters-per-token heuristic."""
    return max(1, int(len(text or "") / 4))


def estimate_openai_cost_usd(input_text: str, output_text: str, model: str) -> float | None:
    """Estimate OpenAI API cost for common demo models.

    The values are intentionally approximate and only meant for demo telemetry.
    Unknown models return None instead of pretending to know exact pricing.
    """
    rates_per_million = {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4.1-mini": (0.40, 1.60),
        "gpt-4.1-nano": (0.10, 0.40),
    }
    if model not in rates_per_million:
        return None
    input_rate, output_rate = rates_per_million[model]
    input_cost = approximate_token_count(input_text) * input_rate / 1_000_000
    output_cost = approximate_token_count(output_text) * output_rate / 1_000_000
    return round(input_cost + output_cost, 6)


def format_cost(cost: float | None) -> str:
    """Format a cost estimate for display."""
    if cost is None:
        return "not estimated"
    return f"${cost:.6f}"


def combine_chunk_text(chunks: Iterable[dict], max_chars: int = 12000) -> str:
    """Join chunk text into a bounded context string."""
    parts: list[str] = []
    total = 0
    for chunk in chunks:
        page = chunk.get("page", "")
        text = normalize_whitespace(chunk.get("text", ""))
        if not text:
            continue
        labeled = f"[Page {page}] {text}"
        remaining = max_chars - total
        if remaining <= 0:
            break
        parts.append(labeled[:remaining])
        total += len(parts[-1])
    return "\n\n".join(parts)


def safe_paper_id(name: str) -> str:
    """Create a stable paper identifier from a file name or title."""
    stem = os.path.splitext(os.path.basename(name))[0]
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "paper"
