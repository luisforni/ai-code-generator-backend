import os
import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from providers import (
    AnthropicProvider,
    OpenAIProvider,
    GroqProvider,
    OllamaProvider,
    GenerateRequest,
    ProviderInfo,
)

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROVIDERS: dict[str, AnthropicProvider | OpenAIProvider | GroqProvider | OllamaProvider] = {
    "anthropic": AnthropicProvider(),
    "openai": OpenAIProvider(),
    "groq": GroqProvider(),
    "ollama": OllamaProvider(),
}

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000"
).split(",")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AI Code Generator backend started")
    yield
    logger.info("Backend shutting down")


app = FastAPI(
    title="AI Code Generator",
    description="Multi-provider AI code generator API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "providers": list(PROVIDERS.keys())}


@app.get("/providers", response_model=list[ProviderInfo])
async def get_providers():
    result = []
    for pid, provider in PROVIDERS.items():
        models = provider.get_models()
        if pid == "ollama":
            models = await provider.get_local_models()  # type: ignore[attr-defined]

        result.append(
            ProviderInfo(
                id=pid,
                name=provider.provider_name,
                models=models,
                requires_key=pid in ("anthropic", "openai", "groq"),
                local=pid == "ollama",
            )
        )
    return result


@app.get("/ollama/models")
async def get_ollama_models():
    provider: OllamaProvider = PROVIDERS["ollama"]  # type: ignore[assignment]
    models = await provider.get_local_models()
    return {"models": models}


@app.post("/generate")
async def generate(request: GenerateRequest):
    provider_id = request.model.split("/")[0] if "/" in request.model else "anthropic"
    if "/" in request.model:
        provider_id, model_id = request.model.split("/", 1)
        request = request.model_copy(update={"model": model_id})
    else:
        provider_id = _infer_provider(request.model)

    provider = PROVIDERS.get(provider_id)
    if not provider:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider_id}")

    async def event_generator() -> AsyncIterator[dict]:
        try:
            async for chunk in provider.generate_stream(request):
                yield {"data": json.dumps({"content": chunk, "done": False})}
            yield {"data": json.dumps({"content": "", "done": True})}
        except ValueError as e:
            yield {"data": json.dumps({"error": str(e), "done": True})}
        except Exception as e:
            logger.exception("Generation error")
            yield {"data": json.dumps({"error": str(e), "done": True})}

    return EventSourceResponse(event_generator())


def _infer_provider(model_id: str) -> str:
    if model_id.startswith("claude"):
        return "anthropic"
    if model_id.startswith(("gpt", "o1", "o3")):
        return "openai"
    if model_id.startswith(("llama", "mixtral", "gemma")):
        return "groq"
    return "ollama"
