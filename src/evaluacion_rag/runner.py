"""Ejecución de un barrido de configuraciones RAG.

El runner mide cada caso de extremo a extremo: embedding de la pregunta,
recuperación, generación, citas y, opcionalmente, fidelidad con un juez. La
agregación separa recuperación de generación para no confundir las causas de un fallo.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from asistente_rag.config import Settings
from asistente_rag.evaluation.metrics import (
    exact_match,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from asistente_rag.evaluation.runner import EvalCase, load_dataset
from asistente_rag.providers.base import ChatMessage, LLMProvider
from asistente_rag.rag.pipeline import retrieved_sources
from asistente_rag.rag.prompts import NO_ANSWER, build_context, build_user_prompt
from asistente_rag.rag.store import RetrievedChunk, VectorStore

from evaluacion_rag.citations import (
    citation_coverage,
    citation_validity,
    is_no_answer,
)
from evaluacion_rag.config import ModelConfig, RunConfig, SweepConfig
from evaluacion_rag.indexes import IndexManifest, ensure_index
from evaluacion_rag.judge import JudgeVerdict, judge_answer
from evaluacion_rag.prompts import prompt_for

ChatFactory = Callable[[ModelConfig], LLMProvider]
StoreFactory = Callable[[str], VectorStore]


@dataclass(frozen=True, slots=True)
class SourceView:
    title: str
    source: str
    page: int | None
    distance: float
    excerpt: str


@dataclass(frozen=True, slots=True)
class CaseResult:
    id: str
    question: str
    reference: str
    expected_source: str | None
    answer: str
    sources: list[SourceView]
    exact_match: float
    token_f1: float
    recall_at_k: float
    reciprocal_rank: float
    source_in_context: float
    citation_validity: float
    citation_coverage: float
    no_answer: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    judge: JudgeVerdict | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "pregunta": self.question,
            "referencia": self.reference,
            "fuente_esperada": self.expected_source,
            "respuesta": self.answer,
            "fuentes": [
                {
                    "titulo": source.title,
                    "fuente": source.source,
                    "pagina": source.page,
                    "distancia": round(source.distance, 4),
                    "fragmento": source.excerpt,
                }
                for source in self.sources
            ],
            "metricas": {
                "coincidencia_exacta": self.exact_match,
                "f1_tokens": self.token_f1,
                "recall_at_k": self.recall_at_k,
                "rr": self.reciprocal_rank,
                "fuente_en_contexto": self.source_in_context,
                "validez_citas": self.citation_validity,
                "cobertura_citas": self.citation_coverage,
                "negativa": self.no_answer,
                "latencia_ms": self.latency_ms,
                "tokens_prompt": self.prompt_tokens,
                "tokens_completion": self.completion_tokens,
                "tokens_totales": self.total_tokens,
                "coste_usd": self.cost_usd,
            },
            "juez": None if self.judge is None else _judge_dict(self.judge),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class RunResult:
    config: RunConfig
    index_manifest_id: str
    metrics: dict[str, float]
    cases: list[CaseResult]
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.config.id,
            "indice": {
                "id": self.index_manifest_id,
                "fragmento": self.config.index.chunk_size,
                "solapamiento": self.config.index.chunk_overlap,
            },
            "modelo": {
                "proveedor": self.config.model.provider.value,
                "nombre": self.config.model.model,
                "embeddings_proveedor": self.config.model.embedding_provider.value,
                "embeddings_modelo": self.config.model.embedding_model,
                "temperatura": self.config.model.temperature,
                "max_tokens": self.config.model.max_tokens,
            },
            "top_k": self.config.top_k,
            "prompt": self.config.prompt.value,
            "repeticion": self.config.repetition,
            "duracion_s": self.duration_s,
            "metricas": self.metrics,
            "casos": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True, slots=True)
class SweepReport:
    generated_at: str
    dataset: str
    docs: str
    runs: list[RunResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generado_en": self.generated_at,
            "dataset": self.dataset,
            "documentos": self.docs,
            "runs": [run.to_dict() for run in self.runs],
        }

    def ranked(self, metric: str, *, descending: bool = True) -> list[RunResult]:
        return sorted(
            self.runs,
            key=lambda run: run.metrics.get(metric, 0.0),
            reverse=descending,
        )


def _judge_dict(verdict: JudgeVerdict) -> dict[str, Any]:
    return {
        "afirmaciones": [
            {"texto": claim.text, "soportada": claim.supported} for claim in verdict.claims
        ],
        "total": verdict.total,
        "soportadas": verdict.supported,
        "sin_soporte": verdict.unsupported,
        "tasa_alucinacion": verdict.hallucination_rate,
        "latencia_ms": verdict.latency_ms,
        "tokens_totales": verdict.total_tokens,
        "error": verdict.error,
    }


def _sources(retrieved: Sequence[RetrievedChunk]) -> list[SourceView]:
    return [
        SourceView(
            title=item.chunk.title,
            source=item.chunk.source,
            page=item.chunk.page,
            distance=item.distance,
            excerpt=(
                item.chunk.text
                if len(item.chunk.text) <= 280
                else f"{item.chunk.text[:280]}…"
            ),
        )
        for item in retrieved
    ]


def _cost(
    model: ModelConfig,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    return (
        prompt_tokens / 1_000_000 * model.input_price_per_million
        + completion_tokens / 1_000_000 * model.output_price_per_million
    )


async def run_case(
    case: EvalCase,
    store: VectorStore,
    chat: LLMProvider,
    embedder: LLMProvider,
    *,
    run: RunConfig,
    judge_chat: LLMProvider | None = None,
) -> CaseResult:
    """Ejecuta un caso y devuelve todas sus métricas, sin lanzar excepciones."""

    started = time.perf_counter()
    system_prompt = prompt_for(run.prompt)
    retrieved: list[RetrievedChunk] = []
    answer = NO_ANSWER
    prompt_tokens = 0
    completion_tokens = 0
    error: str | None = None
    judge: JudgeVerdict | None = None

    try:
        vectors = await embedder.embed([case.question])
        retrieved = store.query(vectors[0], run.top_k) if vectors else []
        context = build_context(retrieved)

        if retrieved:
            completion = await chat.complete(
                [
                    ChatMessage.system(system_prompt),
                    ChatMessage.user(build_user_prompt(case.question, retrieved)),
                ],
                temperature=run.model.temperature,
                max_tokens=run.model.max_tokens,
            )
            answer = completion.text
            prompt_tokens = completion.prompt_tokens
            completion_tokens = completion.completion_tokens

        if judge_chat is not None and retrieved and not is_no_answer(answer):
            try:
                judge = await judge_answer(judge_chat, case.question, context, answer)
            except Exception as exc:  # El juez no debe tumbar el caso
                judge = JudgeVerdict(claims=[], error=f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # Frontera del experimento: un caso no detiene el barrido
        error = f"{type(exc).__name__}: {exc}"

    latency_ms = (time.perf_counter() - started) * 1000
    sources = _sources(retrieved)
    retrieved_names = retrieved_sources(retrieved)
    expected = case.source
    no_answer = is_no_answer(answer) if error is None else False

    return CaseResult(
        id=case.id,
        question=case.question,
        reference=case.reference,
        expected_source=expected,
        answer=answer,
        sources=sources,
        exact_match=exact_match(answer, case.reference) if error is None else 0.0,
        token_f1=token_f1(answer, case.reference) if error is None else 0.0,
        recall_at_k=(
            recall_at_k(retrieved_names, expected, run.top_k)
            if expected is not None and error is None
            else 0.0
        ),
        reciprocal_rank=(
            reciprocal_rank(retrieved_names, expected)
            if expected is not None and error is None
            else 0.0
        ),
        source_in_context=(
            float(expected in retrieved_names)
            if expected is not None and error is None
            else 0.0
        ),
        citation_validity=(
            citation_validity(answer, len(retrieved)) if error is None else 0.0
        ),
        citation_coverage=(
            citation_coverage(answer, len(retrieved)) if error is None else 0.0
        ),
        no_answer=no_answer,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=_cost(run.model, prompt_tokens, completion_tokens),
        judge=judge,
        error=error,
    )


def aggregate(cases: Sequence[CaseResult]) -> dict[str, float]:
    """Agrega métricas por caso y separa las negativas de las citas."""

    answered = [case for case in cases if case.succeeded and not case.no_answer]
    judged = [
        case
        for case in cases
        if case.succeeded and case.judge is not None and case.judge.error is None
    ]
    latencies = [case.latency_ms for case in cases if case.succeeded]
    judge_errors = sum(
        1 for case in cases if case.judge is not None and case.judge.error is not None
    )

    metrics: dict[str, float] = {
        "casos": float(len(cases)),
        "errores": float(sum(1 for case in cases if not case.succeeded)),
        "recall_at_k": mean([case.recall_at_k for case in cases]),
        "mrr": mean([case.reciprocal_rank for case in cases]),
        "tasa_fuente_correcta": mean([case.source_in_context for case in cases]),
        "coincidencia_exacta": mean([case.exact_match for case in cases]),
        "f1_tokens": mean([case.token_f1 for case in cases]),
        "tasa_negativa": mean([1.0 if case.no_answer else 0.0 for case in cases]),
        "validez_citas": mean([case.citation_validity for case in answered]),
        "cobertura_citas": mean([case.citation_coverage for case in answered]),
        "latencia_media_ms": mean(latencies),
        "latencia_p50_ms": percentile(latencies, 50),
        "latencia_p95_ms": percentile(latencies, 95),
        "tokens_prompt": float(sum(case.prompt_tokens for case in cases)),
        "tokens_completion": float(sum(case.completion_tokens for case in cases)),
        "tokens_totales": float(sum(case.total_tokens for case in cases)),
        "tokens_por_caso": mean([float(case.total_tokens) for case in cases]),
        "coste_usd": sum(case.cost_usd for case in cases),
        "juez_errores": float(judge_errors),
    }

    if judged:
        metrics["tasa_alucinacion"] = mean(
            [case.judge.hallucination_rate for case in judged if case.judge is not None]
        )
        metrics["tasa_soporte"] = 1.0 - metrics["tasa_alucinacion"]
        metrics["afirmaciones_medias"] = mean(
            [float(case.judge.total) for case in judged if case.judge is not None]
        )
    return metrics


async def run_experiment(
    run: RunConfig,
    cases: Sequence[EvalCase],
    store: VectorStore,
    chat: LLMProvider,
    embedder: LLMProvider,
    *,
    index_manifest_id: str,
    judge_chat: LLMProvider | None = None,
) -> RunResult:
    """Ejecuta todos los casos de una configuración."""

    started = time.perf_counter()
    results: list[CaseResult] = []
    for case in cases:
        results.append(
            await run_case(
                case,
                store,
                chat,
                embedder,
                run=run,
                judge_chat=judge_chat,
            )
        )
    duration_s = time.perf_counter() - started
    return RunResult(
        config=run,
        index_manifest_id=index_manifest_id,
        metrics=aggregate(results),
        cases=results,
        duration_s=duration_s,
    )


async def run_sweep(
    config: SweepConfig,
    *,
    base_settings: Settings,
    chat_factory: ChatFactory,
    embedder_factory: ChatFactory,
    store_factory: StoreFactory,
    judge_factory: ChatFactory | None = None,
    force_index: bool = False,
) -> SweepReport:
    """Construye los índices una vez y ejecuta todas las combinaciones."""

    cases = load_dataset(config.dataset)
    if config.max_cases is not None:
        cases = cases[: config.max_cases]

    runs = config.expand()
    stores: dict[str, VectorStore] = {}
    manifests: dict[str, IndexManifest] = {}
    chat_cache: dict[str, LLMProvider] = {}
    embedder_cache: dict[str, LLMProvider] = {}
    judge_cache: dict[str, LLMProvider] = {}

    for run in runs:
        key = run.index_key
        if key in stores:
            continue
        store = store_factory(key)
        if key not in embedder_cache:
            embedder_cache[key] = embedder_factory(run.model)
        manifests[key] = await ensure_index(
            index=run.index,
            model=run.model,
            docs=config.docs,
            cache_dir=config.cache_dir,
            store=store,
            embedder=embedder_cache[key],
            base_settings=base_settings,
            force=force_index,
        )
        stores[key] = store

    results: list[RunResult] = []
    for run in runs:
        if run.model.id not in chat_cache:
            chat_cache[run.model.id] = chat_factory(run.model)
        chat = chat_cache[run.model.id]
        embedder = embedder_cache[run.index_key]
        judge_chat = None
        if config.judge:
            judge_model = config.judge_model or run.model
            if judge_model.id not in judge_cache:
                judge_cache[judge_model.id] = (judge_factory or chat_factory)(judge_model)
            judge_chat = judge_cache[judge_model.id]
        results.append(
            await run_experiment(
                run,
                cases,
                stores[run.index_key],
                chat,
                embedder,
                index_manifest_id=manifests[run.index_key].id,
                judge_chat=judge_chat,
            )
        )

    providers: list[LLMProvider] = []
    seen: set[int] = set()
    for provider in [*chat_cache.values(), *embedder_cache.values(), *judge_cache.values()]:
        if id(provider) not in seen:
            seen.add(id(provider))
            providers.append(provider)
    for provider in providers:
        await provider.aclose()

    return SweepReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dataset=str(config.dataset),
        docs=str(config.docs),
        runs=results,
    )
