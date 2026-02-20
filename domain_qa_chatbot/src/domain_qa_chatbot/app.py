from __future__ import annotations

import os
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.responses import FileResponse

from domain_qa_chatbot.config import load_settings
from domain_qa_chatbot.schemas import ChatRequest, ChatResponse, ClearRequest, HealthResponse
from domain_qa_chatbot.service import ChatEngine

settings = load_settings()
app = FastAPI(title="Domain QA Chatbot")


def _load_prompt_assets() -> tuple[str, list[dict]]:
    system_prompt = settings.system_prompt_path.read_text(encoding="utf-8").strip()
    payload = yaml.safe_load(settings.few_shots_path.read_text(encoding="utf-8")) or {}
    few_shots = []
    for example in payload.get("examples", []):
        few_shots.append({"role": "user", "content": example["user"]})
        few_shots.append({"role": "assistant", "content": example["assistant"]})
    return system_prompt, few_shots


SYSTEM_PROMPT, FEW_SHOT_EXAMPLES = _load_prompt_assets()
engine = ChatEngine(settings, SYSTEM_PROMPT, FEW_SHOT_EXAMPLES)


@app.get("/")
def index():
    path = Path(__file__).resolve().parent / "web" / "index.html"
    return FileResponse(
        path,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/web/app.js")
def web_js():
    path = Path(__file__).resolve().parent / "web" / "app.js"
    return FileResponse(
        path,
        media_type="application/javascript",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        provider=settings.provider,
        index_loaded=engine.index is not None,
        mode="vertex",
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    payload = engine.answer(request.message, request.session_id)
    return ChatResponse(**payload)


@app.post("/clear")
def clear(request: ClearRequest):
    engine.clear(request.session_id)
    return {"ok": True}


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("domain_qa_chatbot.app:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
