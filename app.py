import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_CONNECT_TIMEOUT = float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "5"))
OLLAMA_REQUEST_TIMEOUT = float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "120"))
STATIC_DIR = Path(__file__).parent / "static"

DEFAULT_CORS_ORIGINS = (
    "http://localhost,"
    "http://127.0.0.1,"
    "http://localhost:80,"
    "http://127.0.0.1:80,"
    "http://localhost:8000,"
    "http://127.0.0.1:8000"
)


def parse_cors_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32_000)
    model: str = Field(default="llama3.2", min_length=1, max_length=128)


class ChatResponse(BaseModel):
    response: str
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http_client = httpx.AsyncClient(
        base_url=OLLAMA_BASE_URL,
        timeout=httpx.Timeout(
            connect=OLLAMA_CONNECT_TIMEOUT,
            read=OLLAMA_REQUEST_TIMEOUT,
            write=OLLAMA_REQUEST_TIMEOUT,
            pool=OLLAMA_CONNECT_TIMEOUT,
        ),
    )
    yield
    await app.state.http_client.aclose()


app = FastAPI(title="Startup Beta", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    client: httpx.AsyncClient = request.app.state.http_client

    try:
        response = await client.post(
            "/api/generate",
            json={
                "model": body.model,
                "prompt": body.prompt,
                "stream": False,
            },
        )
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Cannot connect to Ollama. Ensure it is running on the host "
                f"and reachable at {OLLAMA_BASE_URL}."
            ),
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Ollama request timed out. Try again or choose a smaller prompt.",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unexpected error communicating with Ollama: {exc}",
        ) from exc

    if response.status_code == 404:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{body.model}' was not found. Pull it with: ollama pull {body.model}",
        )

    if response.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned an error ({response.status_code}): {response.text}",
        )

    payload = response.json()
    text = payload.get("response", "")
    if not isinstance(text, str):
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an unexpected response format.",
        )

    return ChatResponse(response=text, model=body.model)


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
