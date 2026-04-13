import os
from typing import AsyncIterator
from openai import AsyncOpenAI
from .base import BaseProvider, GenerateRequest


MODELS = [
    {"id": "gpt-4o", "name": "GPT-4o", "context": "128k"},
    {"id": "gpt-4o-mini", "name": "GPT-4o Mini", "context": "128k"},
    {"id": "gpt-4-turbo", "name": "GPT-4 Turbo", "context": "128k"},
    {"id": "gpt-3.5-turbo", "name": "GPT-3.5 Turbo", "context": "16k"},
]


class OpenAIProvider(BaseProvider):
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY", "")
        self._client = AsyncOpenAI(api_key=api_key) if api_key else None

    @property
    def provider_id(self) -> str:
        return "openai"

    @property
    def provider_name(self) -> str:
        return "OpenAI"

    def get_models(self) -> list[dict]:
        return MODELS

    async def generate_stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        if not self._client:
            raise ValueError("OPENAI_API_KEY is not configured")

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
