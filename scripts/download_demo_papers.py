"""Download a tiny set of public demo papers for local testing.

The downloaded PDFs are intentionally ignored by git. They are useful for a
demo recording, but they should not be committed to the public repository.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


DEMO_PAPERS = {
    "rag_lewis_2020.pdf": "https://arxiv.org/pdf/2005.11401.pdf",
    "attention_vaswani_2017.pdf": "https://arxiv.org/pdf/1706.03762.pdf",
}


def download_file(url: str, destination: Path) -> None:
    """Download one file from a URL to a destination path."""
    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


def download_demo_papers(output_dir: Path) -> list[Path]:
    """Download the configured demo papers into the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for file_name, url in DEMO_PAPERS.items():
        target = output_dir / file_name
        if target.exists():
            downloaded.append(target)
            continue
        download_file(url, target)
        downloaded.append(target)
    return downloaded


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description="Download public demo PDFs")
    parser.add_argument(
        "--output-dir",
        default="examples/demo_papers",
        help="Directory for downloaded demo PDFs",
    )
    return parser


def main() -> None:
    """Download demo papers and print their paths."""
    args = build_parser().parse_args()
    paths = download_demo_papers(Path(args.output_dir))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
