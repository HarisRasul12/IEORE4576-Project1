from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse

from domain_qa_chatbot.config import load_settings
from domain_qa_chatbot.schemas import ChatRequest, ChatResponse, ClearRequest, HealthResponse
from domain_qa_chatbot.service import ChatEngine

settings = load_settings()
app = FastAPI(title="Domain QA Chatbot")
engine = ChatEngine(settings)


@app.get("/")
def index():
    path = Path(__file__).resolve().parent / "web" / "index.html"
    return FileResponse(path)


@app.get("/web/app.js")
def web_js():
    path = Path(__file__).resolve().parent / "web" / "app.js"
    return FileResponse(path, media_type="application/javascript")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        provider=settings.provider,
        index_loaded=engine.index is not None,
        mode="cpu" if settings.provider == "local_cpu" else "vertex",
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
    uvicorn.run("domain_qa_chatbot.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
