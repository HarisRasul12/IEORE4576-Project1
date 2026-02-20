from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    provider: str
    vertex_model: str
    top_k: int
    candidate_k: int
    vertex_allow_general_knowledge: bool

    @property
    def data_raw_pdf(self) -> Path:
        return self.project_root / "data" / "raw" / "methodology-sp-us-indices.pdf"

    @property
    def chunks_path(self) -> Path:
        return self.project_root / "data" / "processed" / "chunks.jsonl"

    @property
    def tfidf_path(self) -> Path:
        return self.project_root / "data" / "processed" / "tfidf.joblib"

    @property
    def system_prompt_path(self) -> Path:
        return self.project_root / "src" / "domain_qa_chatbot" / "prompt" / "system_prompt.md"

    @property
    def few_shots_path(self) -> Path:
        return self.project_root / "src" / "domain_qa_chatbot" / "prompt" / "few_shots.yaml"


def load_settings() -> Settings:
    root = Path(__file__).resolve().parents[2]
    allow_general = os.getenv("VERTEX_ALLOW_GENERAL_KNOWLEDGE", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    return Settings(
        project_root=root,
        provider="vertex",
        vertex_model=os.getenv("VERTEX_MODEL", "vertex_ai/gemini-2.0-flash-lite"),
        top_k=int(os.getenv("RETRIEVAL_TOP_K", "12")),
        candidate_k=int(os.getenv("RETRIEVAL_CANDIDATE_K", "50")),
        vertex_allow_general_knowledge=allow_general,
    )
