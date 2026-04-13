import os
from typing import AsyncIterator
import anthropic
from .base import BaseProvider, GenerateRequest


MODELS = [
    {"id": "claude-sonnet-4-6", "name": "Claude Sonnet 4.6", "context": "200k"},
    {"id": "claude-opus-4-6", "name": "Claude Opus 4.6", "context": "200k"},
    {"id": "claude-haiku-4-5-20251001", "name": "Claude Haiku 4.5", "context": "200k"},
]


class AnthropicProvider(BaseProvider):
    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self._client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else None

    @property
    def provider_id(self) -> str:
        return "anthropic"

    @property
    def provider_name(self) -> str:
        return "Anthropic Claude"

    def get_models(self) -> list[dict]:
        return MODELS

    async def generate_stream(self, request: GenerateRequest) -> AsyncIterator[str]:
        if not self._client:
            raise ValueError("ANTHROPIC_API_KEY is not configured")

        system = self.build_system_prompt(request.task, request.language)
        user_message = self.build_user_message(request)

        async with self._client.messages.stream(
            model=request.model,
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            async for text in stream.text_stream:
                yield text
