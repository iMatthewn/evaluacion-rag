from __future__ import annotations

import pytest

from evaluacion_rag.judge import (
    JudgeVerdict,
    build_judge_prompt,
    judge_answer,
    parse_judge_response,
)
from tests.fakes import FakeProvider

VALID = '{"afirmaciones": [{"texto": "RAG usa documentos", "soportada": true}, ' \
        '{"texto": "RAG entrena el modelo", "soportada": false}]}'


def test_parse_plain_json() -> None:
    claims = parse_judge_response(VALID)

    assert len(claims) == 2
    assert claims[0].supported is True
    assert claims[1].supported is False


def test_parse_fenced_json() -> None:
    claims = parse_judge_response(f"```json\n{VALID}\n```")

    assert len(claims) == 2


def test_parse_json_surrounded_by_text() -> None:
    claims = parse_judge_response(f"Claro, aquí está:\n{VALID}\nEspero que ayude.")

    assert len(claims) == 2


def test_parse_rejects_missing_json() -> None:
    with pytest.raises(ValueError, match="JSON"):
        parse_judge_response("no hay objeto")


def test_parse_rejects_invalid_json() -> None:
    with pytest.raises(ValueError, match="JSON inválido"):
        parse_judge_response('{"afirmaciones": [')


def test_parse_rejects_missing_claims() -> None:
    with pytest.raises(ValueError, match="afirmaciones"):
        parse_judge_response('{"otra": []}')


def test_parse_rejects_bad_claim_shape() -> None:
    with pytest.raises(ValueError, match="texto"):
        parse_judge_response('{"afirmaciones": [{"texto": 1, "soportada": true}]}')


def test_judge_prompt_includes_all_parts() -> None:
    prompt = build_judge_prompt("¿Qué es RAG?", "Contexto [1]", "Respuesta [1].")

    assert "¿Qué es RAG?" in prompt
    assert "Contexto [1]" in prompt
    assert "Respuesta [1]." in prompt


async def test_judge_answer_computes_rates() -> None:
    provider = FakeProvider([VALID])

    verdict = await judge_answer(provider, "¿Qué es RAG?", "Contexto", "Respuesta")

    assert verdict.total == 2
    assert verdict.supported == 1
    assert verdict.unsupported == 1
    assert verdict.hallucination_rate == 0.5
    assert verdict.support_rate == 0.5
    assert verdict.total_tokens == 15
    assert verdict.error is None


async def test_judge_answer_records_parse_errors() -> None:
    provider = FakeProvider(["no es JSON"])

    verdict = await judge_answer(provider, "pregunta", "contexto", "respuesta")

    assert isinstance(verdict, JudgeVerdict)
    assert verdict.claims == []
    assert verdict.error is not None
    assert verdict.hallucination_rate == 0.0
