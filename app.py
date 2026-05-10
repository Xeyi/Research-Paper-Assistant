"""Streamlit web UI for the Research Paper Assistant."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.baseline import baseline_answer
from src.chunker import chunk_documents
from src.compare import compare_papers
from src.evaluation import evaluate_baseline_vs_rag
from src.generator import generate_answer, generate_summary
from src.pdf_loader import load_pdf
from src.retriever import PaperRetriever
from src.utils import combine_chunk_text, format_cost, safe_paper_id


UPLOAD_DIR = Path("uploaded_papers")


def save_uploaded_pdf(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> Path:
    """Save a Streamlit-uploaded PDF to the local upload directory."""
    UPLOAD_DIR.mkdir(exist_ok=True)
    safe_name = f"{safe_paper_id(uploaded_file.name)}.pdf"
    target = UPLOAD_DIR / safe_name
    target.write_bytes(uploaded_file.getbuffer())
    return target


@st.cache_data(show_spinner=False)
def load_and_chunk_pdf(path: str) -> tuple[list[dict], list[dict]]:
    """Load a PDF and return page and chunk dictionaries."""
    pages = load_pdf(path)
    chunks = chunk_documents(pages)
    return pages, chunks


def build_retriever(chunks: list[dict]) -> PaperRetriever:
    """Build a fresh retriever for the given chunks."""
    retriever = PaperRetriever()
    retriever.add_documents(chunks)
    return retriever


def render_evidence(evidence: list[dict], expanded: bool = False) -> None:
    """Render evidence snippets as Streamlit expanders."""
    if not evidence:
        st.info("No evidence snippets available.")
        return
    for index, item in enumerate(evidence, start=1):
        title = (
            f"Evidence {index}: {item.get('paper_id', 'paper')} "
            f"page {item.get('page', '?')} "
            f"(score {item.get('score', 0.0)})"
        )
        with st.expander(title, expanded=expanded):
            st.write(item.get("text", ""))


def paper_options(processed: dict[str, dict]) -> list[str]:
    """Return user-facing paper labels for select boxes."""
    return list(processed.keys())


def render_status(processed: dict[str, dict]) -> None:
    """Show extracted page and chunk counts."""
    if not processed:
        st.info("Upload at least one PDF to begin.")
        return
    for label, item in processed.items():
        st.success(
            f"{label}: {len(item['pages'])} pages extracted, "
            f"{len(item['chunks'])} chunks indexed."
        )


def render_summary_tab(processed: dict[str, dict], show_raw: bool) -> None:
    """Render the paper summarization tab."""
    st.subheader("Summarize")
    if not processed:
        st.warning("Upload a PDF in the sidebar first.")
        return
    selected = st.selectbox("Paper", paper_options(processed), key="summary_paper")
    if st.button("Generate Summary", type="primary"):
        item = processed[selected]
        with st.spinner("Generating structured summary..."):
            result = generate_summary(item["paper_id"], item["chunks"])
        st.markdown(result["summary"])
        st.caption(
            f"{result['confidence_note']} Latency: {result['latency_seconds']}s. "
            f"Estimated cost: {format_cost(result['estimated_cost_usd'])}."
        )
        render_evidence(result["evidence"], expanded=show_raw)


def render_ask_tab(
    processed: dict[str, dict],
    mode: str,
    top_k: int,
    show_raw: bool,
) -> None:
    """Render the question-answering tab."""
    st.subheader("Ask Questions")
    if not processed:
        st.warning("Upload a PDF in the sidebar first.")
        return
    selected = st.selectbox("Paper", paper_options(processed), key="ask_paper")
    question = st.text_input("Question", value="What is the main method?")
    if st.button("Answer Question", type="primary"):
        item = processed[selected]
        with st.spinner("Searching paper and generating answer..."):
            if mode == "Baseline":
                paper_text = combine_chunk_text(item["chunks"], max_chars=80000)
                result = baseline_answer(question, paper_text)
            else:
                evidence = item["retriever"].retrieve(question, top_k=top_k)
                result = generate_answer(question, evidence, mode="rag")
        st.markdown("### Answer")
        st.write(result["answer"])
        st.caption(
            f"{result['confidence_note']} Latency: {result['latency_seconds']}s. "
            f"Estimated cost: {format_cost(result['estimated_cost_usd'])}."
        )
        render_evidence(result["evidence"], expanded=show_raw)


def render_compare_tab(processed: dict[str, dict], show_raw: bool) -> None:
    """Render the two-paper comparison tab."""
    st.subheader("Compare Papers")
    if len(processed) < 2:
        st.warning("Upload at least two PDFs to compare papers.")
        return
    labels = paper_options(processed)
    paper_a = st.selectbox("Paper A", labels, key="compare_a")
    paper_b = st.selectbox("Paper B", labels, index=1, key="compare_b")
    if paper_a == paper_b:
        st.info("Choose two different papers.")
        return
    if st.button("Compare Papers", type="primary"):
        with st.spinner("Retrieving evidence and comparing papers..."):
            retriever = PaperRetriever()
            result = compare_papers(
                processed[paper_a]["chunks"],
                processed[paper_b]["chunks"],
                retriever,
            )
        st.markdown(result["markdown_table"])
        if show_raw:
            st.markdown("### Evidence by Aspect")
            for aspect, evidence_group in result["evidence"].items():
                with st.expander(aspect):
                    st.markdown("**Paper A evidence**")
                    render_evidence(evidence_group["paper_a"], expanded=False)
                    st.markdown("**Paper B evidence**")
                    render_evidence(evidence_group["paper_b"], expanded=False)


def render_evaluation_tab(processed: dict[str, dict], top_k: int) -> None:
    """Render the baseline-vs-RAG evaluation tab."""
    st.subheader("Baseline vs RAG")
    if not processed:
        st.warning("Upload a PDF in the sidebar first.")
        return
    selected = st.selectbox("Paper", paper_options(processed), key="eval_paper")
    custom_question = st.text_input(
        "Optional additional evaluation question",
        value="What limitation does the paper discuss?",
    )
    if st.button("Run Evaluation", type="primary"):
        item = processed[selected]
        paper_text = combine_chunk_text(item["chunks"], max_chars=90000)
        questions = None
        if custom_question.strip():
            from src.evaluation import DEFAULT_EVALUATION_QUESTIONS

            questions = DEFAULT_EVALUATION_QUESTIONS + [custom_question.strip()]
        with st.spinner("Scoring baseline and RAG answers..."):
            result = evaluate_baseline_vs_rag(
                paper_text,
                item["retriever"],
                questions=questions,
                top_k=top_k,
            )
        st.markdown(result["markdown_table"])
        st.info(result["summary"])
        with st.expander("Generated answers"):
            for row in result["rows"]:
                st.markdown(f"**{row['system']} - {row['question']}**")
                st.write(row["answer"])


def render_demo_guide_tab() -> None:
    """Render a concise demo guide for video recording."""
    st.subheader("Demo Guide")
    st.markdown(
        """
1. Introduce the problem: research papers are long, dense, and hard to compare quickly.
2. Upload one PDF and point out the extracted page and chunk counts.
3. Generate a structured summary and show that it includes evidence snippets.
4. Ask a targeted question such as "What is the main method?" and expand the retrieved evidence.
5. Upload a second PDF, open Compare Papers, and generate the comparison table.
6. Open Baseline vs RAG and show groundedness, evidence support,
   and completeness.
7. Mention that OpenAI is optional; without an API key, the app uses
   deterministic local fallback generation.
"""
    )


def process_uploads(uploaded_files: list) -> dict[str, dict]:
    """Process uploaded PDFs into page, chunk, and retriever objects."""
    processed: dict[str, dict] = {}
    for uploaded_file in uploaded_files:
        path = save_uploaded_pdf(uploaded_file)
        pages, chunks = load_and_chunk_pdf(str(path))
        if not pages:
            processed[uploaded_file.name] = {
                "paper_id": safe_paper_id(uploaded_file.name),
                "pages": [],
                "chunks": [],
                "retriever": PaperRetriever(),
                "path": path,
            }
            continue
        retriever = build_retriever(chunks)
        processed[uploaded_file.name] = {
            "paper_id": pages[0]["paper_id"],
            "pages": pages,
            "chunks": chunks,
            "retriever": retriever,
            "path": path,
        }
    return processed


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="Research Paper Assistant", layout="wide")
    st.title("Research Paper Assistant")
    st.caption("CSC 7644 final project: evidence-supported paper reading with RAG.")

    with st.sidebar:
        st.header("Papers")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        mode = st.radio("Answer mode", ["RAG", "Baseline"], horizontal=True)
        top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=5)
        show_raw = st.checkbox("Show raw retrieved chunks", value=True)

    processed = process_uploads(uploaded_files or [])
    render_status(processed)

    tabs = st.tabs(
        [
            "Summarize",
            "Ask Questions",
            "Compare Papers",
            "Baseline vs RAG",
            "Demo Guide",
        ]
    )
    with tabs[0]:
        render_summary_tab(processed, show_raw)
    with tabs[1]:
        render_ask_tab(processed, mode, top_k, show_raw)
    with tabs[2]:
        render_compare_tab(processed, show_raw)
    with tabs[3]:
        render_evaluation_tab(processed, top_k)
    with tabs[4]:
        render_demo_guide_tab()


if __name__ == "__main__":
    main()
