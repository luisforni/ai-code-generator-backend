import os
from typing import AsyncIterator
from groq import AsyncGroq
from .base import BaseProvider, GenerateRequest


MODELS = [
    {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B", "context": "128k"},
    {"id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B Instant", "context": "128k"},
    {"id": "mixtral-8x7b-32768", "name": "Mixtral 8x7B", "context": "32k"},
    {"id": "gemma2-9b-it", "name": "Gemma 2 9B", "context": "8k"},
]


class GroqProvider(BaseProvider):
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY", "")
        self._client = AsyncGroq(api_key=api_key) if api_key else None

    @property
    def provider_id(self) -> str:
        return "groq"

    @property
    def provider_name(self) -> str:
        return "Groq"

    def get_models(self) -> list[dict]:
        return MODELS

    async def generate_stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        if not self._client:
            raise ValueError("GROQ_API_KEY is not configured")

        system = self.build_system_prompt(request.task, request.language)
        user_message = self.build_user_message(request)

        stream = await self._client.chat.completions.create(
            model=request.model,
            stream=True,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
