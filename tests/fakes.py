from __future__ import annotations

import hashlib
from collections.abc import Sequence

from asistente_rag.providers.base import ChatMessage, Completion


def hash_vector(text: str, dimensions: int = 8) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [digest[index % len(digest)] / 255 for index in range(dimensions)]


class FakeProvider:
    """Proveedor determinista para tests offline."""

    name = "fake"
    chat_model = "fake-chat"
    embedding_model = "fake-embed"

    def __init__(
        self,
        answers: Sequence[str] | None = None,
        *,
        answer: str = "ok",
        dimensions: int = 8,
        fail: bool = False,
    ) -> None:
        self.answers = list(answers) if answers is not None else None
        self.answer = answer
        self.dimensions = dimensions
        self.fail = fail
        self.calls: list[Sequence[ChatMessage]] = []
        self.embedded: list[Sequence[str]] = []
        self.closed = False

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> Completion:
        if self.fail:
            raise RuntimeError("proveedor caído")
        self.calls.append(messages)
        text = self.answers.pop(0) if self.answers else self.answer
        return Completion(
            text=text,
            model=self.chat_model,
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=12.5,
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded.append(texts)
        return [hash_vector(text, self.dimensions) for text in texts]

    async def aclose(self) -> None:
        self.closed = True
