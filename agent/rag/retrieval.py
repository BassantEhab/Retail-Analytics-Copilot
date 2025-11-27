"""TF-IDF based document retrieval system for RAG."""
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Chunk:
    """Represents a single document chunk."""
    id: str  # format: "filename::chunk{index}"
    content: str
    source: str  # filename
    chunk_idx: int


class TFIDFRetriever:
    """Simple TF-IDF based retriever for local docs."""

    def __init__(self, docs_dir: str = "docs", chunk_size: int = 300):
        """
        Initialize retriever.

        Args:
            docs_dir: Directory containing markdown files
            chunk_size: Approximate chars per chunk (split by paragraphs)
        """
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Chunk] = []
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_df=0.95,
            min_df=1,
            ngram_range=(1, 2),
        )
        self.tfidf_matrix = None

        # Load and chunk documents
        self._load_and_chunk_docs(chunk_size)

        # Build TF-IDF index
        if self.chunks:
            chunk_texts = [chunk.content for chunk in self.chunks]
            self.tfidf_matrix = self.vectorizer.fit_transform(chunk_texts)

    def _load_and_chunk_docs(self, chunk_size: int) -> None:
        """Load markdown files and split into chunks."""
        if not self.docs_dir.exists():
            print(f"Warning: docs directory {self.docs_dir} not found")
            return

        for md_file in self.docs_dir.glob("*.md"):
            with open(md_file, "r", encoding="utf-8") as f:
                content = f.read()

            # Split by paragraphs (double newline or headers)
            paragraphs = re.split(r'\n\n+', content)

            chunk_idx = 0
            current_chunk = ""

            for para in paragraphs:
                if not para.strip():
                    continue

                if len(current_chunk) + len(para) < chunk_size:
                    current_chunk += "\n" + para if current_chunk else para
                else:
                    if current_chunk.strip():
                        chunk_id = f"{md_file.stem}::chunk{chunk_idx}"
                        self.chunks.append(
                            Chunk(
                                id=chunk_id,
                                content=current_chunk.strip(),
                                source=md_file.name,
                                chunk_idx=chunk_idx,
                            )
                        )
                        chunk_idx += 1
                    current_chunk = para

            # Add final chunk
            if current_chunk.strip():
                chunk_id = f"{md_file.stem}::chunk{chunk_idx}"
                self.chunks.append(
                    Chunk(
                        id=chunk_id,
                        content=current_chunk.strip(),
                        source=md_file.name,
                        chunk_idx=chunk_idx,
                    )
                )

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top-k chunks for a query.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of dicts with id, content, source, score
        """
        if not self.chunks or self.tfidf_matrix is None:
            return []

        # Transform query
        query_vec = self.vectorizer.transform([query])

        # Compute similarity (cosine similarity via dot product on normalized TF-IDF)
        scores = query_vec.dot(self.tfidf_matrix.T).toarray().flatten()

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only return non-zero scores
                chunk = self.chunks[idx]
                results.append({
                    "id": chunk.id,
                    "content": chunk.content,
                    "source": chunk.source,
                    "score": float(scores[idx]),
                })

        return results

    def get_all_chunk_ids(self) -> List[str]:
        """Return all available chunk IDs."""
        return [chunk.id for chunk in self.chunks]

    def get_chunk_by_id(self, chunk_id: str) -> str:
        """Get chunk content by ID."""
        for chunk in self.chunks:
            if chunk.id == chunk_id:
                return chunk.content
        return ""


if __name__ == "__main__":
    # Test retrieval
    retriever = TFIDFRetriever("docs")

    test_queries = [
        "What is the return policy for beverages?",
        "Average Order Value calculation",
        "Summer promotion dates",
        "Which categories are perishable?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        results = retriever.retrieve(query, top_k=2)
        for result in results:
            print(f"  [{result['id']}] (score: {result['score']:.3f})")
            print(f"    {result['content'][:100]}...")
