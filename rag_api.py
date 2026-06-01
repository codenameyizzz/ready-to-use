import json
import os
import threading
import time
import uuid
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from rag_engine import DOMAIN_REJECTION_MESSAGE, RagEngine, normalize_answer_mode


API_KEY = os.getenv("RAG_API_KEY", "rag-local-key")
MODEL_PREFIX = os.getenv("RAG_API_MODEL_PREFIX", "toba-rag")
DEFAULT_MODE = normalize_answer_mode(os.getenv("RAG_ANSWER_MODE", "auto"))
SUPPORTED_MODES = ("auto", "llm", "direct")

app = FastAPI(title="Toba RAG OpenAI-Compatible API", version="1.0.0")

_ENGINE_CACHE: dict[str, RagEngine] = {}
_ENGINE_LOCK = threading.Lock()


def build_model_id(mode: str) -> str:
    return f"{MODEL_PREFIX}-{mode}"


MODEL_TO_MODE = {build_model_id(mode): mode for mode in SUPPORTED_MODES}
MODEL_TO_MODE.update({mode: mode for mode in SUPPORTED_MODES})


def require_api_key(authorization: str | None) -> None:
    if not API_KEY:
        return

    expected = f"Bearer {API_KEY}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


def get_engine(mode: str) -> RagEngine:
    normalized_mode = normalize_answer_mode(mode)
    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.get(normalized_mode)
        if engine is None:
            engine = RagEngine(answer_mode=normalized_mode)
            _ENGINE_CACHE[normalized_mode] = engine
        return engine


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    parts.append(text)
                continue

            if not isinstance(item, dict):
                continue

            if item.get("type") in {"text", "input_text"}:
                text = str(item.get("text") or "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()

    return ""


def extract_latest_user_query(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            text = extract_text(message.get("content"))
            if text:
                return text
    return ""


def resolve_mode(model_name: str | None) -> str:
    if model_name:
        normalized = MODEL_TO_MODE.get(model_name.strip())
        if normalized:
            return normalized
    return DEFAULT_MODE


def build_completion_payload(model_name: str, answer: str, completion_id: str, created: int) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def stream_completion_payload(model_name: str, answer: str, completion_id: str, created: int):
    first_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": answer},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

    final_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
@app.get("/models")
def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_api_key(authorization)

    models = []
    for mode in SUPPORTED_MODES:
        models.append(
            {
                "id": build_model_id(mode),
                "object": "model",
                "created": 0,
                "owned_by": "ready-to-used",
                "permission": [],
                "metadata": {
                    "answer_mode": mode,
                    "default": mode == DEFAULT_MODE,
                },
            }
        )

    return {"object": "list", "data": models}


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
def chat_completions(payload: dict[str, Any], authorization: str | None = Header(default=None)):
    require_api_key(authorization)

    messages = payload.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="messages must be a non-empty list")

    query = extract_latest_user_query(messages)
    if not query:
        raise HTTPException(status_code=400, detail="No user message found in request")

    model_name = str(payload.get("model") or build_model_id(DEFAULT_MODE))
    mode = resolve_mode(model_name)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    try:
        engine = get_engine(mode)
        result = engine.ask(query)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    answer = str(result.get("answer") or "").strip()
    if not answer:
        raise HTTPException(status_code=500, detail="RAG engine returned an empty response")

    response_model = build_model_id(mode)
    if payload.get("stream"):
        return StreamingResponse(
            stream_completion_payload(response_model, answer, completion_id, created),
            media_type="text/event-stream",
        )

    return JSONResponse(build_completion_payload(response_model, answer, completion_id, created))
