from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pdfplumber
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

from domain_qa_chatbot.config import load_settings


def _read_pdf(path: Path) -> str:
    text = []
    try:
        reader = PdfReader(str(path))
        for page in reader.pages:
            text.append(page.extract_text() or "")
    except Exception:
        text = []

    if sum(len(t) for t in text) > 1000:
        return "\n".join(text)

    alt = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            alt.append(page.extract_text() or "")
    return "\n".join(alt)


def _split_sections(text: str) -> list[tuple[str, str]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sections: list[tuple[str, str]] = []
    current_title = "General"
    buf: list[str] = []

    heading_re = re.compile(r"^(?:[0-9]+\.|[A-Z][A-Za-z\s]{3,60})$")
    for line in lines:
        if heading_re.match(line) and len(line.split()) <= 10:
            if buf:
                sections.append((current_title, " ".join(buf)))
            current_title = line
            buf = []
        else:
            buf.append(line)

    if buf:
        sections.append((current_title, " ".join(buf)))
    return sections


def _chunk_text(sections: list[tuple[str, str]], window: int = 850, overlap: int = 120):
    chunks = []
    for sec_idx, (title, content) in enumerate(sections):
        start = 0
        chunk_num = 0
        while start < len(content):
            end = min(len(content), start + window)
            piece = content[start:end].strip()
            if len(piece) > 80:
                chunks.append(
                    {
                        "chunk_id": f"sec{sec_idx:03d}_chunk{chunk_num:03d}",
                        "section": title,
                        "text": piece,
                    }
                )
                chunk_num += 1
            if end == len(content):
                break
            start = end - overlap
    return chunks


def main() -> None:
    settings = load_settings()
    settings.chunks_path.parent.mkdir(parents=True, exist_ok=True)

    raw_text = _read_pdf(settings.data_raw_pdf)
    sections = _split_sections(raw_text)
    chunks = _chunk_text(sections)

    with settings.chunks_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")

    vectorizer = TfidfVectorizer(stop_words="english", max_features=12000)
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix}, settings.tfidf_path)

    print(f"Wrote {len(chunks)} chunks to {settings.chunks_path}")
    print(f"Wrote TF-IDF index to {settings.tfidf_path}")


if __name__ == "__main__":
    main()
