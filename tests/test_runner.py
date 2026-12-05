from __future__ import annotations

import json
from pathlib import Path

import pytest
from asistente_rag.config import Settings
from asistente_rag.evaluation.runner import EvalCase
from asistente_rag.rag.chunking import Chunk
from asistente_rag.rag.prompts import NO_ANSWER
from asistente_rag.rag.store import MemoryStore

from evaluacion_rag.config import IndexConfig, ModelConfig, PromptName, RunConfig, SweepConfig
from evaluacion_rag.runner import aggregate, run_case, run_experiment, run_sweep
from tests.fakes import FakeProvider

JUDGE_JSON = (
    '{"afirmaciones": [{"texto": "RAG usa documentos", "soportada": true}, '
    '{"texto": "RAG entrena el modelo", "soportada": false}]}'
)


def _chunk() -> Chunk:
    return Chunk(
        id="a",
        text="RAG combina búsqueda y generación.",
        source="a.md",
        title="A",
        chunk_index=0,
    )


def _store() -> MemoryStore:
    store = MemoryStore()
    store.upsert([_chunk()], [[0.5] * 8])
    return store


def _run(top_k: int = 2) -> RunConfig:
    return RunConfig(
        id="run",
        index=IndexConfig(chunk_size=900, chunk_overlap=150),
        model=ModelConfig(),
        top_k=top_k,
        prompt=PromptName.ESTRICTO,
        repetition=1,
    )


def _case() -> EvalCase:
    return EvalCase(
        id="1",
        question="¿Qué es RAG?",
        reference="RAG combina búsqueda y generación.",
        source="a.md",
    )


async def test_run_case_measures_retrieval_generation_and_citations() -> None:
    chat = FakeProvider(answer="RAG combina búsqueda y generación [1].")

    result = await run_case(_case(), _store(), chat, FakeProvider(), run=_run())

    assert result.error is None
    assert result.recall_at_k == 1.0
    assert result.reciprocal_rank == 1.0
    assert result.citation_validity == 1.0
    assert result.citation_coverage == 1.0
    assert result.no_answer is False
    assert result.total_tokens == 15
    assert result.sources[0].source == "a.md"


async def test_run_case_without_context_returns_refusal() -> None:
    chat = FakeProvider()

    result = await run_case(_case(), MemoryStore(), chat, FakeProvider(), run=_run())

    assert result.answer == NO_ANSWER
    assert result.no_answer is True
    assert result.recall_at_k == 0.0
    assert result.total_tokens == 0
    assert chat.calls == []


async def test_run_case_records_provider_errors() -> None:
    chat = FakeProvider(fail=True)

    result = await run_case(_case(), _store(), chat, FakeProvider(), run=_run())

    assert result.error is not None
    assert "proveedor caído" in result.error
    assert result.token_f1 == 0.0


async def test_run_case_calls_the_judge_when_requested() -> None:
    chat = FakeProvider(answer="RAG combina búsqueda y generación [1].")
    judge = FakeProvider([JUDGE_JSON])

    result = await run_case(
        _case(),
        _store(),
        chat,
        FakeProvider(),
        run=_run(),
        judge_chat=judge,
    )

    assert result.judge is not None
    assert result.judge.total == 2
    assert result.judge.hallucination_rate == 0.5


async def test_run_case_skips_the_judge_on_refusal() -> None:
    judge = FakeProvider([JUDGE_JSON])

    result = await run_case(
        _case(),
        MemoryStore(),
        FakeProvider(),
        FakeProvider(),
        run=_run(),
        judge_chat=judge,
    )

    assert result.judge is None
    assert judge.calls == []


def test_aggregate_separates_negatives_and_judge_metrics() -> None:
    from evaluacion_rag.judge import Claim, JudgeVerdict
    from evaluacion_rag.runner import CaseResult

    def case(
        identifier: str,
        *,
        f1: float,
        no_answer: bool = False,
        judge: JudgeVerdict | None = None,
    ) -> CaseResult:
        return CaseResult(
            id=identifier,
            question="q",
            reference="r",
            expected_source="a.md",
            answer="a",
            sources=[],
            exact_match=0.0,
            token_f1=f1,
            recall_at_k=1.0,
            reciprocal_rank=1.0,
            source_in_context=1.0,
            citation_validity=1.0,
            citation_coverage=1.0,
            no_answer=no_answer,
            latency_ms=100.0,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.0,
            judge=judge,
        )

    verdict = JudgeVerdict(
        claims=[
            Claim(text="ok", supported=True),
            Claim(text="no", supported=False),
        ]
    )
    metrics = aggregate(
        [
            case("1", f1=1.0, judge=verdict),
            case("2", f1=0.0, no_answer=True),
        ]
    )

    assert metrics["casos"] == 2
    assert metrics["f1_tokens"] == 0.5
    assert metrics["tasa_negativa"] == 0.5
    assert metrics["tasa_alucinacion"] == 0.5
    assert metrics["tokens_totales"] == 30.0


async def test_run_experiment_returns_one_result_per_case() -> None:
    cases = [_case(), _case()]

    result = await run_experiment(
        _run(),
        cases,
        _store(),
        FakeProvider(answer="RAG combina búsqueda y generación [1]."),
        FakeProvider(),
        index_manifest_id="idx",
    )

    assert len(result.cases) == 2
    assert result.metrics["casos"] == 2.0
    assert result.index_manifest_id == "idx"


async def test_run_sweep_builds_the_index_and_runs(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nRAG combina búsqueda y generación.", encoding="utf-8")
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "1",
                "question": "¿Qué es RAG?",
                "reference": "RAG combina búsqueda y generación.",
                "source": "a.md",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = SweepConfig(
        docs=docs,
        dataset=dataset,
        indexes=[IndexConfig(chunk_size=200, chunk_overlap=20)],
        models=[ModelConfig()],
        top_k=[2],
        prompts=[PromptName.ESTRICTO],
        cache_dir=tmp_path / "cache",
        max_cases=1,
    )

    report = await run_sweep(
        config,
        base_settings=Settings(_env_file=None),
        chat_factory=lambda model: FakeProvider(answer="RAG combina búsqueda y generación [1]."),
        embedder_factory=lambda model: FakeProvider(),
        store_factory=lambda key: MemoryStore(),
    )

    assert len(report.runs) == 1
    assert report.runs[0].metrics["recall_at_k"] == 1.0
    assert report.runs[0].metrics["f1_tokens"] > 0
    assert (tmp_path / "cache" / f"{report.runs[0].index_manifest_id}.json").exists()


async def test_run_sweep_propagates_configuration_errors(tmp_path: Path) -> None:
    config = SweepConfig(
        docs=tmp_path / "no-existe",
        dataset=tmp_path / "golden.jsonl",
        cache_dir=tmp_path / "cache",
    )
    (tmp_path / "golden.jsonl").write_text(
        json.dumps({"id": "1", "question": "q", "reference": "r"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        await run_sweep(
            config,
            base_settings=Settings(_env_file=None),
            chat_factory=lambda model: FakeProvider(),
            embedder_factory=lambda model: FakeProvider(),
            store_factory=lambda key: MemoryStore(),
        )
