from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluacion_rag.report import (
    load_payload,
    plot_charts,
    render_html,
    render_markdown,
    write_html,
    write_json,
)


def _payload() -> dict[str, object]:
    return {
        "generado_en": "2026-12-04T12:00:00+00:00",
        "dataset": "data/eval/golden.jsonl",
        "documentos": "data/raw",
        "runs": [
            {
                "id": "r1__ollama__k4__estricto",
                "metricas": {
                    "recall_at_k": 1.0,
                    "mrr": 0.9,
                    "f1_tokens": 0.5,
                    "tasa_alucinacion": 0.1,
                    "latencia_p50_ms": 1000.0,
                    "latencia_p95_ms": 2000.0,
                    "tokens_totales": 100.0,
                    "coste_usd": 0.0,
                },
                "casos": [
                    {
                        "id": "1",
                        "pregunta": "¿Qué es RAG?",
                        "respuesta": "RAG combina búsqueda y generación [1].",
                        "metricas": {
                            "f1_tokens": 0.5,
                            "validez_citas": 1.0,
                            "latencia_ms": 1000.0,
                        },
                        "fuentes": [
                            {
                                "titulo": "A",
                                "fuente": "a.md",
                                "distancia": 0.1,
                            }
                        ],
                        "juez": {
                            "afirmaciones": [
                                {"texto": "RAG usa documentos", "soportada": True},
                                {"texto": "RAG entrena", "soportada": False},
                            ],
                            "total": 2,
                            "soportadas": 1,
                            "tasa_alucinacion": 0.5,
                        },
                    }
                ],
            },
            {
                "id": "r2__ollama__k2__conciso",
                "metricas": {
                    "recall_at_k": 0.5,
                    "mrr": 0.4,
                    "f1_tokens": 0.3,
                    "latencia_p50_ms": 500.0,
                    "latencia_p95_ms": 800.0,
                    "tokens_totales": 50.0,
                    "coste_usd": 0.0012,
                },
                "casos": [],
            },
        ],
    }


def test_render_markdown_contains_the_ranking() -> None:
    markdown = render_markdown(_payload())

    assert "# Informe de evaluación RAG" in markdown
    assert "r1__ollama__k4__estricto" in markdown
    assert "50.0 %" in markdown
    assert "10.0 %" in markdown
    assert "Mejor configuración" in markdown


def test_render_html_contains_the_table_and_cases() -> None:
    html = render_html(_payload())

    assert "Informe de evaluación RAG" in html
    assert "r1__ollama__k4__estricto" in html
    assert "¿Qué es RAG?" in html
    assert "RAG usa documentos" in html
    assert "50.0 %" in html


def test_plot_charts_writes_available_charts(tmp_path: Path) -> None:
    charts = plot_charts(_payload(), tmp_path)

    names = {chart.name for chart in charts}
    assert "f1_por_ejecucion.png" in names
    assert "latencia_p95_por_ejecucion.png" in names
    assert "alucinacion_por_ejecucion.png" in names
    assert all(chart.exists() and chart.stat().st_size > 0 for chart in charts)


def test_write_json_and_load_payload_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sweep.json"
    write_json(_payload(), path)

    loaded = load_payload(path)

    assert loaded["dataset"] == "data/eval/golden.jsonl"
    assert len(loaded["runs"]) == 2


def test_load_payload_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_payload(tmp_path / "no-existe.json")


def test_load_payload_rejects_wrong_shape(tmp_path: Path) -> None:
    path = tmp_path / "raro.json"
    path.write_text(json.dumps({"sin": "runs"}), encoding="utf-8")

    with pytest.raises(ValueError, match="forma"):
        load_payload(path)


def test_write_html_creates_index(tmp_path: Path) -> None:
    charts = plot_charts(_payload(), tmp_path)
    path = write_html(_payload(), tmp_path, charts)

    assert path.name == "index.html"
    content = path.read_text(encoding="utf-8")
    assert "data:image/png;base64" in content
