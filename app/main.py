from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.dia_rag import dia_rag
from app.models import ChatRequest, ChatResponse, HealthResponse


app = FastAPI(
    title="DiaRAG API",
    description="API for DiaRAG chat and streaming responses.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse_event(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/api/chat", response_model=ChatResponse, tags=["chat"])
def chat(request: ChatRequest) -> ChatResponse:
    try:
        response = dia_rag.answer(request.question, limit=request.limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponse(
        question=request.question,
        answer=response.answer,
        sources=response.sources,
    )


@app.get("/api/chat/stream", tags=["chat"])
def stream_chat(
    q: str = Query(min_length=1, description="Question to answer from DiaRAG context."),
    limit: int = Query(default=8, ge=1, le=20),
    delay_ms: int = Query(default=0, ge=0, le=5000),
) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[str]:
        yield _sse_event("start", {"question": q})
        try:
            for item in dia_rag.stream_answer(q, limit=limit):
                event_type = item.pop("type")
                yield _sse_event(event_type, item)
                if delay_ms and event_type == "token":
                    await asyncio.sleep(delay_ms / 1000)
        except Exception as exc:
            yield _sse_event("rag_error", {"message": str(exc)})
        finally:
            yield _sse_event("done", {})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
