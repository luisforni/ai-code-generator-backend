from abc import ABC, abstractmethod
from typing import AsyncIterator
from pydantic import BaseModel


class GenerateRequest(BaseModel):
    prompt: str
    model: str
    task: str = "generate"
    language: str = "python"
    context: str = ""
    stream: bool = True


class GenerateResponse(BaseModel):
    content: str
    model: str
    provider: str
    done: bool = False


class ProviderInfo(BaseModel):
    id: str
    name: str
    models: list[dict]
    requires_key: bool
    local: bool = False


class BaseProvider(ABC):
    @property
    @abstractmethod
    def provider_id(self) -> str: ...

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @abstractmethod
    def get_models(self) -> list[dict]: ...

    @abstractmethod
    async def generate_stream(self, request: GenerateRequest) -> AsyncIterator[str]: ...

    def build_system_prompt(self, task: str, language: str) -> str:
        base = (
            "You are an expert software engineer. "
            "Respond ONLY with code and brief inline comments. "
            "Do not include markdown fences unless explicitly requested."
        )
        if task == "generate":
            return (
                f"{base} "
                f"Generate clean, production-ready {language} code for the user's request. "
                "Include type hints, docstrings, and error handling where appropriate."
            )
        if task == "explain":
            return (
                "You are an expert software engineer and educator. "
                "Explain the provided code clearly and concisely. "
                "Describe what it does, how it works, and any important patterns used. "
                "Use markdown formatting with headers and bullet points."
            )
        if task == "improve":
            return (
                f"{base} "
                "Improve the provided code by: adding error handling, type hints, "
                "logging, input validation, performance optimizations, and best practices. "
                "Return only the improved code with brief comments explaining each change."
            )
        return base

    def build_user_message(self, request: GenerateRequest) -> str:
        if request.task == "generate":
            return f"Generate {request.language} code for: {request.prompt}"
        if request.task == "explain":
            return f"Explain this code:\n\n{request.context}"
        if request.task == "improve":
            return (
                f"Original request: {request.prompt}\n\n"
                f"Improve this code:\n\n{request.context}"
            )
        return request.prompt
