# Final Report Outline

Required formatting: 4-5 pages, Times New Roman, 12 pt, 0.5 inch margins,
1.5 line spacing, PDF only.

## Abstract

Write approximately 150-200 words. Summarize the problem of reading and
comparing technical papers, the Research Paper Assistant system, the RAG
architecture, the prompt-only baseline, and the main evaluation findings.
Mention that the app works with optional OpenAI generation or a deterministic
local fallback.

## Introduction and Background

- Explain why research papers are difficult to read quickly and reliably.
- Define the project goal: evidence-supported summarization, question
  answering, and comparison for research PDFs.
- Briefly introduce retrieval-augmented generation and why evidence retrieval
  reduces unsupported answers.
- Position the project as a CSC 7644 Applied LLM Development final project.

## System Design and Implementation

- Describe the pipeline: PDF upload, page-level text extraction, chunking,
  TF-IDF retrieval, answer generation, and evidence display.
- Explain paragraph-aware chunking and overlap.
- Explain the local TF-IDF retriever and optional sentence-transformers path.
- Explain optional OpenAI support and deterministic fallback generation.
- Describe the Streamlit UI tabs and CLI commands.
- Include the Mermaid architecture diagram from `architecture_diagram.md`.

## Results and Evaluation

- Report a small baseline-vs-RAG evaluation using the included evaluation
  script.
- Discuss groundedness, evidence support, completeness, and latency.
- Include a small table of representative questions and scores.
- Explain that the evaluation is a lightweight course demo, not a full
  benchmark.

## Discussion

- Discuss where RAG is more reliable than prompt-only baseline because it
  retrieves focused evidence.
- Discuss cases where retrieval can miss relevant context due to PDF parsing,
  chunking, or wording mismatch.
- Discuss the fallback generator tradeoff: reliable and local, but less fluent
  than an LLM.

## Conclusion

- Summarize the implemented end-to-end application.
- Reiterate that it is demo-ready, public-GitHub-ready, and works without paid
  API access.
- Identify future work such as better PDF parsing, section detection,
  citation extraction, stronger embeddings, and larger evaluation.

## References

- Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks.
- Streamlit documentation.
- pypdf documentation.
- scikit-learn documentation.
- OpenAI API documentation.
- Any additional papers or datasets used in the demo, such as public arXiv
  papers or QASPER if you mention it in the final report.
