# Examples

This directory is for local demo PDFs. The repository does not include
copyrighted papers.

You can use your own PDFs, or download two public arXiv papers for a quick
demo:

```bash
python scripts/download_demo_papers.py
```

Then try:

```bash
python cli.py summarize examples/demo_papers/rag_lewis_2020.pdf
python cli.py ask examples/demo_papers/rag_lewis_2020.pdf "What is retrieval augmented generation?"
python cli.py compare examples/demo_papers/rag_lewis_2020.pdf examples/demo_papers/attention_vaswani_2017.pdf
python cli.py evaluate examples/demo_papers/rag_lewis_2020.pdf
```
