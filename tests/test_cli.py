from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evaluacion_rag.cli import _publish, app
from evaluacion_rag.runner import SweepReport

runner = CliRunner()


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "sweep.yaml"
    path.write_text(
        """
docs: data/raw
dataset: data/eval/golden.jsonl
indexes:
  - chunk_size: 600
    chunk_overlap: 100
models:
  - provider: ollama
    model: llama3.1:8b
top_k: [2, 4]
prompts: [estricto, conciso]
""",
        encoding="utf-8",
    )
    return path


def _payload() -> dict[str, object]:
    return {
        "generado_en": "2026-12-04T12:00:00+00:00",
        "dataset": "data/eval/golden.jsonl",
        "documentos": "data/raw",
        "runs": [
            {
                "id": "r1",
                "metricas": {
                    "recall_at_k": 1.0,
                    "mrr": 0.9,
                    "f1_tokens": 0.5,
                    "latencia_p50_ms": 1000.0,
                    "latencia_p95_ms": 2000.0,
                    "tokens_totales": 100.0,
                    "coste_usd": 0.0,
                },
                "casos": [],
            },
            {
                "id": "r2",
                "metricas": {
                    "recall_at_k": 0.5,
                    "mrr": 0.4,
                    "f1_tokens": 0.3,
                    "latencia_p50_ms": 500.0,
                    "latencia_p95_ms": 800.0,
                    "tokens_totales": 50.0,
                    "coste_usd": 0.0,
                },
                "casos": [],
            },
        ],
    }


def test_barrido_seco_lists_the_combinations(tmp_path: Path) -> None:
    result = runner.invoke(app, ["barrido", "--config", str(_config(tmp_path)), "--seco"])

    assert result.exit_code == 0
    assert "4 ejecuciones" in result.output
    assert "k2" in result.output
    assert "conciso" in result.output


def test_barrido_reports_invalid_configuration(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["barrido", "--config", str(tmp_path / "no-existe.yaml"), "--seco"],
    )

    assert result.exit_code == 1
    assert "configuración inválida" in result.output


def test_informe_regenerates_markdown_and_html(tmp_path: Path) -> None:
    datos = tmp_path / "sweep.json"
    datos.write_text(json.dumps(_payload()), encoding="utf-8")
    salida = tmp_path / "publicado"

    result = runner.invoke(app, ["informe", "--datos", str(datos), "--salida", str(salida)])

    assert result.exit_code == 0
    assert (salida / "informe.md").exists()
    assert (salida / "index.html").exists()
    assert "Markdown" in result.output


def test_informe_reports_a_missing_report(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["informe", "--datos", str(tmp_path / "no-existe.json")],
    )

    assert result.exit_code == 1
    assert "no se pudo leer" in result.output


def test_comparar_orders_by_metric(tmp_path: Path) -> None:
    datos = tmp_path / "sweep.json"
    datos.write_text(json.dumps(_payload()), encoding="utf-8")

    result = runner.invoke(app, ["comparar", "--datos", str(datos), "--metrica", "f1_tokens"])

    assert result.exit_code == 0
    assert "Ranking por f1_tokens" in result.output
    assert "r1" in result.output


def test_publish_writes_json_markdown_html_and_charts(tmp_path: Path) -> None:
    salida = tmp_path / "publicado" / "sweep.json"

    charts = _publish(_payload(), salida)

    assert salida.exists()
    assert salida.with_suffix(".md").exists()
    assert (salida.parent / "index.html").exists()
    assert len(charts) >= 1


def test_barrido_runs_the_sweep_and_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    salida = tmp_path / "publicado" / "sweep.json"

    async def fake_run_sweep(*args, **kwargs):  # type: ignore[no-untyped-def]
        return SweepReport(
            generated_at="2026-12-04T12:00:00+00:00",
            dataset="data/eval/golden.jsonl",
            docs="data/raw",
            runs=[],
        )

    monkeypatch.setattr("evaluacion_rag.cli.run_sweep", fake_run_sweep)

    result = runner.invoke(
        app,
        ["barrido", "--config", str(config), "--salida", str(salida)],
    )

    assert result.exit_code == 0
    assert salida.exists()
    assert (salida.parent / "index.html").exists()
    assert "JSON:" in result.output

