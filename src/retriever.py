"""Local retrieval index for paper chunks."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PaperRetriever:
    """Retrieve relevant paper chunks using TF-IDF or optional embeddings."""

    def __init__(self, use_embeddings: bool = False) -> None:
        """Initialize an empty retriever.

        Args:
            use_embeddings: Try sentence-transformers if it is installed.
        """
        self.use_embeddings = use_embeddings
        self.chunks: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix: Any = None
        self.embedding_model: Any = None
        self.embeddings: np.ndarray | None = None

    def add_documents(self, chunks: list[dict]) -> None:
        """Build or replace the retrieval index from chunk dictionaries."""
        self.chunks = [chunk for chunk in chunks if chunk.get("text", "").strip()]
        if not self.chunks:
            self.vectorizer = None
            self.matrix = None
            self.embeddings = None
            return

        if self.use_embeddings and self._load_embedding_model():
            texts = [chunk["text"] for chunk in self.chunks]
            self.embeddings = self.embedding_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
        )
        self.matrix = self.vectorizer.fit_transform([chunk["text"] for chunk in self.chunks])

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None,
    ) -> list[dict]:
        """Return the top ranked chunks for a query.

        Args:
            query: Natural-language query.
            top_k: Maximum number of chunks to return.
            paper_id: Optional paper_id filter.

        Returns:
            Ranked chunk dictionaries with an added score field.
        """
        if not query.strip() or not self.chunks or top_k <= 0:
            return []

        if self.embeddings is not None and self.embedding_model is not None:
            scores = self._embedding_scores(query)
        elif self.vectorizer is not None and self.matrix is not None:
            scores = self._tfidf_scores(query)
        else:
            return []

        ranked_indices = np.argsort(scores)[::-1]
        results: list[dict] = []
        for index in ranked_indices:
            chunk = self.chunks[int(index)]
            if paper_id and chunk.get("paper_id") != paper_id:
                continue
            result = dict(chunk)
            result["score"] = float(scores[int(index)])
            results.append(result)
            if len(results) >= top_k:
                break
        return results

    def _load_embedding_model(self) -> bool:
        """Load sentence-transformers when available."""
        if self.embedding_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer
        except Exception:
            return False
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        return True

    def _embedding_scores(self, query: str) -> np.ndarray:
        """Compute cosine-like scores from normalized embeddings."""
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(self.embeddings @ query_embedding)

    def _tfidf_scores(self, query: str) -> np.ndarray:
        """Compute cosine similarity scores from the TF-IDF matrix."""
        query_vector = self.vectorizer.transform([query])
        return cosine_similarity(query_vector, self.matrix).flatten()
