"""Métricas de citas: validez, cobertura y negativas.

Las citas son la parte auditable de un RAG. Un número entre corchetes que no
corresponde a ninguna fuente recuperada es peor que no citar: da una falsa sensación
de respaldo.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from asistente_rag.rag.prompts import NO_ANSWER

_CITATION = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_REFUSAL = NO_ANSWER.lower().rstrip(" .")


def extract_citations(text: str) -> list[int]:
    """Devuelve los índices citados, en orden de aparición."""

    return [int(match) for match in _CITATION.findall(text)]


def invalid_citations(text: str, n_sources: int) -> list[int]:
    """Índices citados que no existen en el contexto recuperado."""

    return [index for index in extract_citations(text) if not 1 <= index <= n_sources]


def citation_validity(text: str, n_sources: int) -> float:
    """Proporción de citas que apuntan a una fuente existente.

    Sin citas devuelve 0.0. La agregación excluye las negativas para no penalizar
    una respuesta correcta que no necesita citar nada.
    """

    citations = extract_citations(text)
    if not citations:
        return 0.0
    valid = sum(1 for index in citations if 1 <= index <= n_sources)
    return valid / len(citations)


def citation_coverage(text: str, n_sources: int) -> float:
    """Proporción de frases con al menos una cita válida."""

    sentences = [sentence for sentence in _SENTENCE.split(text.strip()) if sentence.strip()]
    if not sentences:
        return 0.0
    covered = sum(
        1
        for sentence in sentences
        if any(1 <= index <= n_sources for index in extract_citations(sentence))
    )
    return covered / len(sentences)


def is_no_answer(text: str) -> bool:
    """Detecta la negativa explícita del prompt."""

    return _REFUSAL in text.lower()


def unique_in_order(values: Sequence[str]) -> list[str]:
    """Elimina duplicados conservando el orden de relevancia."""

    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered
