import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from domain_qa_chatbot.retrieval.index import RetrievalIndex


def test_retrieval_returns_chunk(tmp_path):
    chunks_path = tmp_path / "chunks.jsonl"
    tfidf_path = tmp_path / "tfidf.joblib"

    chunks = [
        {"chunk_id": "a", "section": "Eligibility", "text": "eligibility and index selection rules"},
        {"chunk_id": "b", "section": "Weighting", "text": "weighting and rebalancing mechanics"},
    ]

    with chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")

    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform([c["text"] for c in chunks])
    joblib.dump({"vectorizer": vec, "matrix": mat}, tfidf_path)

    idx = RetrievalIndex.load(chunks_path, tfidf_path)
    out = idx.retrieve("How does rebalancing work?", top_k=1)
    assert out
    assert out[0][0].chunk_id == "b"
