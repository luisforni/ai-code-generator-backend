import os
import json
from typing import AsyncIterator
import httpx
from .base import BaseProvider, GenerateRequest


DEFAULT_MODELS = [
    {"id": "codellama:7b", "name": "CodeLlama 7B", "context": "16k"},
    {"id": "codellama:13b", "name": "CodeLlama 13B", "context": "16k"},
    {"id": "deepseek-coder:6.7b", "name": "DeepSeek Coder 6.7B", "context": "16k"},
    {"id": "qwen2.5-coder:7b", "name": "Qwen2.5 Coder 7B", "context": "32k"},
    {"id": "llama3.2:3b", "name": "Llama 3.2 3B", "context": "128k"},
    {"id": "mistral:7b", "name": "Mistral 7B", "context": "32k"},
]


class OllamaProvider(BaseProvider):
    def __init__(self):
        self._base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    @property
    def provider_id(self) -> str:
        return "ollama"

    @property
    def provider_name(self) -> str:
        return "Ollama (Local)"

    def get_models(self) -> list[dict]:
        return DEFAULT_MODELS

    async def get_local_models(self) -> list[dict]:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                return [
                    {"id": m["name"], "name": m["name"], "context": "—"}
                    for m in data.get("models", [])
                ]
        except Exception:
            return DEFAULT_MODELS

    async def generate_stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        system = self.build_system_prompt(request.task, request.language)
        user_message = self.build_user_message(request)

        payload = {
            "model": request.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/api/chat",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if data.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
