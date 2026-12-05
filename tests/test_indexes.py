from __future__ import annotations

from pathlib import Path

import pytest
from asistente_rag.config import Settings
from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.pipeline import IngestStats
from asistente_rag.rag.store import MemoryStore

from evaluacion_rag.config import IndexConfig, ModelConfig
from evaluacion_rag.indexes import (
    build_index_settings,
    docs_fingerprint,
    ensure_index,
    index_id,
    read_manifest,
    write_manifest,
)
from tests.fakes import FakeProvider


def _chunk(index: int) -> Chunk:
    return Chunk(
        id=f"c{index}",
        text="contenido",
        source="a.md",
        title="A",
        chunk_index=index,
    )


async def _fake_ingest(docs, store, embedder, settings):  # type: ignore[no-untyped-def]
    count = max(1, settings.chunk_size // 100)
    chunks = [_chunk(index) for index in range(count)]
    store.upsert(chunks, [[0.1] * 8 for _ in chunks])
    return IngestStats(documents=1, chunks=len(chunks), sources=["a.md"])


def test_docs_fingerprint_changes_with_content(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("uno", encoding="utf-8")
    first = docs_fingerprint(tmp_path)

    (tmp_path / "a.md").write_text("dos", encoding="utf-8")
    second = docs_fingerprint(tmp_path)

    assert first != second


def test_docs_fingerprint_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        docs_fingerprint(tmp_path / "no-existe")


def test_docs_fingerprint_rejects_empty_directory(tmp_path: Path) -> None:
    empty = tmp_path / "vacio"
    empty.mkdir()
    with pytest.raises(ValueError, match="No se encontraron"):
        docs_fingerprint(empty)


def test_index_id_depends_on_embeddings() -> None:
    index = IndexConfig()
    first = index_id(index, ModelConfig(embedding_model="nomic-embed-text"))
    second = index_id(index, ModelConfig(embedding_model="text-embedding-3-small"))

    assert first != second
    assert first == index_id(index, ModelConfig(embedding_model="nomic-embed-text"))


def test_build_index_settings_overrides_chunking() -> None:
    base = Settings(_env_file=None)
    settings = build_index_settings(
        base,
        IndexConfig(chunk_size=400, chunk_overlap=50),
        ModelConfig(embedding_model="otro-modelo"),
    )

    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 50
    assert settings.embedding_model == "otro-modelo"


async def test_ensure_index_reuses_a_valid_manifest(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("contenido", encoding="utf-8")
    cache = tmp_path / "cache"
    store = MemoryStore()
    calls: list[int] = []

    async def ingest(docs_path, target, embedder, settings):  # type: ignore[no-untyped-def]
        calls.append(1)
        return await _fake_ingest(docs_path, target, embedder, settings)

    index = IndexConfig(chunk_size=200, chunk_overlap=20)
    model = ModelConfig()
    first = await ensure_index(
        index=index,
        model=model,
        docs=docs,
        cache_dir=cache,
        store=store,
        embedder=FakeProvider(),
        base_settings=Settings(_env_file=None),
        ingest=ingest,
    )
    second = await ensure_index(
        index=index,
        model=model,
        docs=docs,
        cache_dir=cache,
        store=store,
        embedder=FakeProvider(),
        base_settings=Settings(_env_file=None),
        ingest=ingest,
    )

    assert first == second
    assert len(calls) == 1
    assert store.count() == 2
    assert (cache / f"{first.id}.json").exists()


async def test_ensure_index_rebuilds_when_documents_change(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("contenido", encoding="utf-8")
    cache = tmp_path / "cache"
    store = MemoryStore()
    calls: list[int] = []

    async def ingest(docs_path, target, embedder, settings):  # type: ignore[no-untyped-def]
        calls.append(1)
        return await _fake_ingest(docs_path, target, embedder, settings)

    kwargs = {
        "index": IndexConfig(chunk_size=200, chunk_overlap=20),
        "model": ModelConfig(),
        "docs": docs,
        "cache_dir": cache,
        "store": store,
        "embedder": FakeProvider(),
        "base_settings": Settings(_env_file=None),
        "ingest": ingest,
    }
    await ensure_index(**kwargs)  # type: ignore[arg-type]
    (docs / "a.md").write_text("contenido distinto", encoding="utf-8")
    await ensure_index(**kwargs)  # type: ignore[arg-type]

    assert len(calls) == 2


async def test_ensure_index_can_force_a_rebuild(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("contenido", encoding="utf-8")
    store = MemoryStore()
    calls: list[int] = []

    async def ingest(docs_path, target, embedder, settings):  # type: ignore[no-untyped-def]
        calls.append(1)
        return await _fake_ingest(docs_path, target, embedder, settings)

    kwargs = {
        "index": IndexConfig(),
        "model": ModelConfig(),
        "docs": docs,
        "cache_dir": tmp_path / "cache",
        "store": store,
        "embedder": FakeProvider(),
        "base_settings": Settings(_env_file=None),
        "ingest": ingest,
    }
    await ensure_index(**kwargs)  # type: ignore[arg-type]
    await ensure_index(**kwargs, force=True)  # type: ignore[arg-type]

    assert len(calls) == 2


def test_read_manifest_tolerates_corrupt_files(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "roto.json").write_text("{no es json", encoding="utf-8")

    assert read_manifest(cache, "roto") is None
    assert read_manifest(cache, "inexistente") is None


def test_write_manifest_roundtrip(tmp_path: Path) -> None:
    from evaluacion_rag.indexes import IndexManifest

    manifest = IndexManifest(
        id="abc",
        fingerprint="fp",
        chunk_size=900,
        chunk_overlap=150,
        embedding_provider="ollama",
        embedding_model="nomic-embed-text",
        chunks=12,
        sources=["a.md"],
    )

    path = write_manifest(tmp_path, manifest)

    assert path.exists()
    assert read_manifest(tmp_path, "abc") == manifest
