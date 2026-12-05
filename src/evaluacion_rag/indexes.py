"""Índices vectoriales reutilizables entre ejecuciones.

Un barrido con varios ``top_k`` o varios modelos de chat no debe reindexar el corpus
cada vez. El índice se identifica por fragmentación y modelo de embeddings; un
manifiesto con el hash de los documentos evita reutilizar un índice obsoleto.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from asistente_rag.config import Settings
from asistente_rag.providers.base import LLMProvider
from asistente_rag.rag.pipeline import IngestStats, ingest_path
from asistente_rag.rag.store import VectorStore

from evaluacion_rag.config import IndexConfig, ModelConfig

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}

IngestFn = Callable[
    [Path, VectorStore, LLMProvider, Settings],
    Awaitable[IngestStats],
]


def docs_fingerprint(path: Path) -> str:
    """Hash del contenido de todos los documentos soportados."""

    if not path.exists():
        raise FileNotFoundError(f"No se encontró la ruta de documentos: {path}")

    if path.is_file():
        files = [path]
        root = path.parent
    else:
        files = sorted(
            candidate
            for candidate in path.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES
        )
        root = path

    if not files:
        raise ValueError(f"No se encontraron documentos en: {path}")

    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode("utf-8"))
        digest.update(file.read_bytes())
    return digest.hexdigest()


def index_id(index: IndexConfig, model: ModelConfig) -> str:
    """Identificador estable de un índice dentro de la caché."""

    raw = (
        f"{index.id}|{model.embedding_provider.value}|"
        f"{model.embedding_model}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class IndexManifest:
    id: str
    fingerprint: str
    chunk_size: int
    chunk_overlap: int
    embedding_provider: str
    embedding_model: str
    chunks: int
    sources: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> IndexManifest:
        raw_sources = payload.get("sources")
        if not isinstance(raw_sources, list):
            raise ValueError("el manifiesto no contiene una lista de fuentes")
        return cls(
            id=str(payload["id"]),
            fingerprint=str(payload["fingerprint"]),
            chunk_size=int(str(payload["chunk_size"])),
            chunk_overlap=int(str(payload["chunk_overlap"])),
            embedding_provider=str(payload["embedding_provider"]),
            embedding_model=str(payload["embedding_model"]),
            chunks=int(str(payload["chunks"])),
            sources=[str(source) for source in raw_sources],
        )


def _manifest_path(cache_dir: Path, manifest_id: str) -> Path:
    return cache_dir / f"{manifest_id}.json"


def read_manifest(cache_dir: Path, manifest_id: str) -> IndexManifest | None:
    path = _manifest_path(cache_dir, manifest_id)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    try:
        return IndexManifest.from_dict(payload)
    except (KeyError, TypeError, ValueError):
        return None


def write_manifest(cache_dir: Path, manifest: IndexManifest) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _manifest_path(cache_dir, manifest.id)
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def build_index_settings(
    base: Settings,
    index: IndexConfig,
    model: ModelConfig,
) -> Settings:
    """Deriva la configuración de ingesta sin tocar el resto de valores."""

    return base.model_copy(
        update={
            "chunk_size": index.chunk_size,
            "chunk_overlap": index.chunk_overlap,
            "embedding_provider": model.embedding_provider,
            "embedding_model": model.embedding_model,
        }
    )


async def ensure_index(
    *,
    index: IndexConfig,
    model: ModelConfig,
    docs: Path,
    cache_dir: Path,
    store: VectorStore,
    embedder: LLMProvider,
    base_settings: Settings,
    ingest: IngestFn = ingest_path,
    force: bool = False,
) -> IndexManifest:
    """Reutiliza el índice si sigue vigente; si no, lo reconstruye."""

    manifest_id = index_id(index, model)
    fingerprint = docs_fingerprint(docs)
    existing = read_manifest(cache_dir, manifest_id)

    if (
        not force
        and existing is not None
        and existing.fingerprint == fingerprint
        and existing.chunks == store.count()
    ):
        return existing

    store.reset()
    settings = build_index_settings(base_settings, index, model)
    stats = await ingest(docs, store, embedder, settings)
    manifest = IndexManifest(
        id=manifest_id,
        fingerprint=fingerprint,
        chunk_size=index.chunk_size,
        chunk_overlap=index.chunk_overlap,
        embedding_provider=model.embedding_provider.value,
        embedding_model=model.embedding_model,
        chunks=stats.chunks,
        sources=stats.sources,
    )
    write_manifest(cache_dir, manifest)
    return manifest
