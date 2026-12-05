from __future__ import annotations

import pytest
from asistente_rag.config import Settings

_ISOLATED = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_MODEL",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for variable in _ISOLATED:
        monkeypatch.delenv(variable, raising=False)
    return Settings(_env_file=None)
