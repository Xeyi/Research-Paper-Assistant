"""Command-line interface for the Research Paper Assistant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.baseline import baseline_answer
from src.chunker import chunk_documents
from src.compare import compare_papers
from src.evaluation import evaluate_baseline_vs_rag
from src.generator import generate_answer, generate_summary
from src.pdf_loader import load_pdf
from src.retriever import PaperRetriever
from src.utils import combine_chunk_text, format_cost


def load_paper(path: str) -> dict:
    """Load one PDF into pages, chunks, and a retriever."""
    pages = load_pdf(path)
    chunks = chunk_documents(pages)
    retriever = PaperRetriever()
    retriever.add_documents(chunks)
    paper_id = pages[0]["paper_id"] if pages else Path(path).stem
    return {"paper_id": paper_id, "pages": pages, "chunks": chunks, "retriever": retriever}


def configure_output_encoding() -> None:
    """Configure stdout for Unicode-heavy PDF text when supported."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def print_evidence(evidence: list[dict]) -> None:
    """Print evidence snippets to the terminal."""
    if not evidence:
        print("\nNo evidence snippets available.")
        return
    print("\nEvidence:")
    for index, item in enumerate(evidence, start=1):
        print(
            f"\n[{index}] {item.get('paper_id', 'paper')} page "
            f"{item.get('page', '?')} score={item.get('score', 0.0)}"
        )
        print(item.get("text", ""))


def print_result(result: dict) -> None:
    """Print an answer-like result with telemetry and evidence."""
    print(result.get("answer") or result.get("summary", ""))
    print(
        "\n"
        f"{result.get('confidence_note', '')} "
        f"Latency: {result.get('latency_seconds', 0.0)}s. "
        f"Estimated cost: {format_cost(result.get('estimated_cost_usd'))}."
    )
    print_evidence(result.get("evidence", []))


def summarize_command(args: argparse.Namespace) -> None:
    """Run the summarize command."""
    paper = load_paper(args.pdf)
    if not paper["chunks"]:
        print("Could not extract usable text from the PDF.")
        return
    result = generate_summary(paper["paper_id"], paper["chunks"])
    print_result(result)


def ask_command(args: argparse.Namespace) -> None:
    """Run the ask command."""
    paper = load_paper(args.pdf)
    if not paper["chunks"]:
        print("Could not extract usable text from the PDF.")
        return
    if args.mode == "baseline":
        paper_text = combine_chunk_text(paper["chunks"], max_chars=90000)
        result = baseline_answer(args.question, paper_text)
    else:
        evidence = paper["retriever"].retrieve(args.question, top_k=args.top_k)
        result = generate_answer(args.question, evidence, mode="rag")
    print_result(result)


def compare_command(args: argparse.Namespace) -> None:
    """Run the compare command."""
    paper_a = load_paper(args.paper_a)
    paper_b = load_paper(args.paper_b)
    if not paper_a["chunks"] or not paper_b["chunks"]:
        print("Could not extract usable text from one or both PDFs.")
        return
    result = compare_papers(paper_a["chunks"], paper_b["chunks"], PaperRetriever())
    print(result["markdown_table"])
    print("\nEvidence snippets are grouped by aspect in the returned data structure.")


def evaluate_command(args: argparse.Namespace) -> None:
    """Run the evaluate command."""
    paper = load_paper(args.pdf)
    if not paper["chunks"]:
        print("Could not extract usable text from the PDF.")
        return
    paper_text = combine_chunk_text(paper["chunks"], max_chars=90000)
    result = evaluate_baseline_vs_rag(
        paper_text,
        paper["retriever"],
        questions=None,
        top_k=args.top_k,
    )
    print(result["markdown_table"])
    print("\n" + result["summary"])


def demo_command(_: argparse.Namespace) -> None:
    """Print a terminal-friendly demo guide."""
    print(
        """
Research Paper Assistant CLI demo

1. Summarize a paper:
   python cli.py summarize examples/sample.pdf

2. Ask an evidence-supported question:
   python cli.py ask examples/sample.pdf "What is the main method?"

3. Compare two papers:
   python cli.py compare examples/paper1.pdf examples/paper2.pdf

4. Run the baseline-vs-RAG evaluation:
   python cli.py evaluate examples/sample.pdf

The project does not bundle copyrighted papers. Place your own PDFs in examples/
or pass any local PDF path. The app works without OPENAI_API_KEY by using a
deterministic fallback generator.
""".strip()
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for all CLI commands."""
    parser = argparse.ArgumentParser(description="Research Paper Assistant CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    summarize = subparsers.add_parser("summarize", help="Summarize a PDF paper")
    summarize.add_argument("pdf", help="Path to a PDF paper")
    summarize.set_defaults(func=summarize_command)

    ask = subparsers.add_parser("ask", help="Ask a question about a PDF paper")
    ask.add_argument("pdf", help="Path to a PDF paper")
    ask.add_argument("question", help="Question to ask")
    ask.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    ask.add_argument(
        "--mode",
        choices=["rag", "baseline"],
        default="rag",
        help="Answering mode",
    )
    ask.set_defaults(func=ask_command)

    compare = subparsers.add_parser("compare", help="Compare two PDF papers")
    compare.add_argument("paper_a", help="Path to first PDF")
    compare.add_argument("paper_b", help="Path to second PDF")
    compare.set_defaults(func=compare_command)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate baseline vs RAG")
    evaluate.add_argument("pdf", help="Path to a PDF paper")
    evaluate.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    evaluate.set_defaults(func=evaluate_command)

    demo = subparsers.add_parser("demo", help="Print a suggested demo flow")
    demo.set_defaults(func=demo_command)
    return parser


def main() -> None:
    """Parse CLI arguments and dispatch the selected command."""
    configure_output_encoding()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
