from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Chunk:
    chunk_id: str
    section: str
    text: str


class RetrievalIndex:
    def __init__(self, vectorizer: TfidfVectorizer, matrix, chunks: list[Chunk]):
        self.vectorizer = vectorizer
        self.matrix = matrix
        self.chunks = chunks
        self.chunk_tokens = [self._tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.chunk_tokens)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]{2,}", text.lower())

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        vmin, vmax = float(values.min()), float(values.max())
        if vmax - vmin < 1e-9:
            return np.zeros_like(values)
        return (values - vmin) / (vmax - vmin)

    @classmethod
    def load(cls, chunks_path: Path, tfidf_path: Path) -> "RetrievalIndex":
        if not chunks_path.exists() or not tfidf_path.exists():
            raise FileNotFoundError("Run ingest first: missing chunks/index artifacts.")
        chunks = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                chunks.append(Chunk(**rec))
        artifact = joblib.load(tfidf_path)
        return cls(artifact["vectorizer"], artifact["matrix"], chunks)

    def retrieve(self, query: str, top_k: int = 4, candidate_k: int = 18) -> list[tuple[Chunk, float]]:
        q_tokens = self._tokenize(query)
        query_vec = self.vectorizer.transform([query])

        tfidf_scores = (self.matrix @ query_vec.T).toarray().ravel()
        bm25_scores = np.array(self.bm25.get_scores(q_tokens))

        tfidf_n = self._normalize(tfidf_scores)
        bm25_n = self._normalize(bm25_scores)
        hybrid = (0.58 * tfidf_n) + (0.42 * bm25_n)

        candidate_idx = np.argsort(hybrid)[::-1][:candidate_k]
        q_set = set(q_tokens)

        reranked = []
        for idx in candidate_idx:
            text_tokens = set(self.chunk_tokens[idx])
            lexical_overlap = len(q_set & text_tokens) / max(1, len(q_set))
            final_score = float((0.78 * hybrid[idx]) + (0.22 * lexical_overlap))
            if final_score <= 0:
                continue
            reranked.append((idx, final_score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in reranked[:top_k]:
            results.append((self.chunks[idx], float(score)))
        return results
