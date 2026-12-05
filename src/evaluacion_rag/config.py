"""Configuración del banco de evaluación.

Un barrido es el producto cartesiano de índices, modelos, valores de ``top_k`` y
prompts. Cada combinación se convierte en un ``RunConfig`` con un identificador
estable, de modo que los informes se puedan comparar entre ejecuciones.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import yaml
from asistente_rag.config import ProviderName
from pydantic import BaseModel, Field, model_validator


class PromptName(StrEnum):
    """Nombres de prompt disponibles, validados al cargar la configuración."""

    ESTRICTO = "estricto"
    CONCISO = "conciso"
    ABIERTO = "abierto"

    @classmethod
    def values(cls) -> set[str]:
        return {prompt.value for prompt in cls}


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


class IndexConfig(BaseModel):
    """Parámetros de fragmentación que definen un índice vectorial."""

    chunk_size: int = Field(default=900, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    @model_validator(mode="after")
    def _validate_overlap(self) -> IndexConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap debe ser menor que chunk_size")
        return self

    @property
    def id(self) -> str:
        return f"c{self.chunk_size}-o{self.chunk_overlap}"


class ModelConfig(BaseModel):
    """Modelo de chat y de embeddings, con su precio para estimar el coste."""

    provider: ProviderName = ProviderName.OLLAMA
    model: str = "llama3.1:8b"
    embedding_provider: ProviderName = ProviderName.OLLAMA
    embedding_model: str = "nomic-embed-text"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    input_price_per_million: float = Field(default=0.0, ge=0.0)
    output_price_per_million: float = Field(default=0.0, ge=0.0)

    @property
    def id(self) -> str:
        return f"{self.provider.value}-{_slug(self.model)}"


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Una ejecución concreta del banco de evaluación."""

    id: str
    index: IndexConfig
    model: ModelConfig
    top_k: int
    prompt: PromptName
    repetition: int

    @property
    def index_key(self) -> str:
        """Clave del índice: dos modelos que comparten embeddings reutilizan índice."""

        return (
            f"{self.index.id}-{self.model.embedding_provider.value}-"
            f"{_slug(self.model.embedding_model)}"
        )


class SweepConfig(BaseModel):
    """Definición completa de un barrido, cargable desde YAML."""

    docs: Path = Path("data/raw")
    dataset: Path = Path("data/eval/golden.jsonl")
    indexes: list[IndexConfig] = Field(default_factory=lambda: [IndexConfig()])
    models: list[ModelConfig] = Field(default_factory=lambda: [ModelConfig()])
    top_k: list[int] = Field(default_factory=lambda: [4])
    prompts: list[PromptName] = Field(default_factory=lambda: [PromptName.ESTRICTO])
    judge: bool = False
    judge_model: ModelConfig | None = None
    repetitions: int = Field(default=1, ge=1, le=5)
    max_cases: int | None = Field(default=None, ge=1)
    cache_dir: Path = Path("data/indexes")
    output: Path = Path("reports/sweep.json")

    @model_validator(mode="after")
    def _validate_sweep(self) -> SweepConfig:
        if not self.indexes:
            raise ValueError("indexes no puede estar vacío")
        if not self.models:
            raise ValueError("models no puede estar vacío")
        if not self.top_k:
            raise ValueError("top_k no puede estar vacío")
        if not self.prompts:
            raise ValueError("prompts no puede estar vacío")
        for k in self.top_k:
            if k < 1:
                raise ValueError("top_k debe ser mayor que cero")
        for prompt in self.prompts:
            if prompt not in PromptName.values():
                raise ValueError(
                    f"prompt desconocido: {prompt}. Usa {sorted(PromptName.values())}"
                )
        return self

    def expand(self) -> list[RunConfig]:
        """Genera todas las combinaciones del barrido."""

        runs: list[RunConfig] = []
        for index in self.indexes:
            for model in self.models:
                for top_k in self.top_k:
                    for prompt in self.prompts:
                        for repetition in range(1, self.repetitions + 1):
                            run_id = (
                                f"{index.id}__{model.id}__k{top_k}__{prompt}__r{repetition}"
                            )
                            runs.append(
                                RunConfig(
                                    id=run_id,
                                    index=index,
                                    model=model,
                                    top_k=top_k,
                                    prompt=prompt,
                                    repetition=repetition,
                                )
                            )
        return runs


def load_config(path: Path) -> SweepConfig:
    """Carga y valida un archivo YAML de barrido."""

    if not path.exists():
        raise FileNotFoundError(f"No se encontró la configuración: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"La configuración debe ser un objeto YAML: {path}")
    return SweepConfig.model_validate(payload)
