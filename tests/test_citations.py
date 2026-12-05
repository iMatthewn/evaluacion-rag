from __future__ import annotations

from evaluacion_rag.citations import (
    citation_coverage,
    citation_validity,
    extract_citations,
    invalid_citations,
    is_no_answer,
    unique_in_order,
)


def test_extract_citations_in_order() -> None:
    assert extract_citations("RAG combina búsqueda [1] y generación [2].") == [1, 2]
    assert extract_citations("sin citas") == []


def test_invalid_citations_detects_out_of_range() -> None:
    assert invalid_citations("uno [1], dos [3]", 2) == [3]
    assert invalid_citations("uno [1]", 2) == []


def test_citation_validity() -> None:
    assert citation_validity("uno [1] y dos [2]", 2) == 1.0
    assert citation_validity("uno [1] y dos [3]", 2) == 0.5
    assert citation_validity("sin citas", 2) == 0.0


def test_citation_coverage_counts_sentences() -> None:
    text = "Primera frase [1]. Segunda frase sin cita. Tercera frase [2]."
    assert citation_coverage(text, 2) == 2 / 3


def test_citation_coverage_without_sentences() -> None:
    assert citation_coverage("   ", 2) == 0.0


def test_is_no_answer_matches_the_exact_refusal() -> None:
    assert is_no_answer("No encuentro esa información en los documentos proporcionados.")
    assert is_no_answer("NO ENCUENTRO ESA INFORMACIÓN EN LOS DOCUMENTOS PROPORCIONADOS")
    assert not is_no_answer("RAG combina búsqueda y generación [1].")


def test_unique_in_order_keeps_first_occurrence() -> None:
    assert unique_in_order(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]
