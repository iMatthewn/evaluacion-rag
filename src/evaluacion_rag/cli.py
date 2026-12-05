"""CLI del banco de evaluación."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from asistente_rag.config import Settings, load_settings
from asistente_rag.providers import build_embedding_provider, build_provider
from asistente_rag.rag.store import ChromaStore
from rich.console import Console
from rich.table import Table

from evaluacion_rag.config import ModelConfig, load_config
from evaluacion_rag.report import (
    load_payload,
    plot_charts,
    write_html,
    write_json,
    write_markdown,
)
from evaluacion_rag.runner import SweepReport, run_sweep

app = typer.Typer(
    name="evaluacion-rag",
    help="Barrido reproducible de configuraciones RAG con métricas y coste.",
    no_args_is_help=True,
)
console = Console()


def _settings_for(base: Settings, model: ModelConfig) -> Settings:
    return base.model_copy(
        update={
            "llm_provider": model.provider,
            "llm_model": model.model,
            "embedding_provider": model.embedding_provider,
            "embedding_model": model.embedding_model,
            "temperature": model.temperature,
            "max_tokens": model.max_tokens,
        }
    )


def _print_summary(report: SweepReport) -> None:
    table = Table(title="Resultados del barrido")
    for column in [
        "Ejecución",
        "Recall@k",
        "MRR",
        "F1",
        "Alucinación",
        "p50",
        "p95",
        "Tokens",
        "Coste",
    ]:
        table.add_column(column, overflow="fold")

    for run in report.ranked("f1_tokens"):
        metrics = run.metrics
        hallucination = (
            f"{metrics['tasa_alucinacion'] * 100:.1f} %"
            if "tasa_alucinacion" in metrics
            else "—"
        )
        table.add_row(
            run.config.id,
            f"{metrics['recall_at_k'] * 100:.1f} %",
            f"{metrics['mrr'] * 100:.1f} %",
            f"{metrics['f1_tokens'] * 100:.1f} %",
            hallucination,
            f"{metrics['latencia_p50_ms'] / 1000:.2f} s",
            f"{metrics['latencia_p95_ms'] / 1000:.2f} s",
            f"{metrics['tokens_totales']:.0f}",
            "local" if metrics["coste_usd"] == 0 else f"${metrics['coste_usd']:.4f}",
        )
    console.print(table)


def _publish(payload: dict[str, object], output: Path) -> list[Path]:
    """Escribe JSON, Markdown, gráficos y HTML a partir del mismo payload."""

    write_json(payload, output)
    charts = plot_charts(payload, output.parent)
    write_markdown(payload, output.with_suffix(".md"))
    write_html(payload, output.parent, charts)
    return charts


@app.command()
def barrido(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="YAML con el barrido a ejecutar."),
    ] = Path("configs/rapido.yaml"),
    salida: Annotated[
        Path | None,
        typer.Option("--salida", "-o", help="Ruta del informe JSON."),
    ] = None,
    seco: Annotated[
        bool,
        typer.Option("--seco", help="Muestra las combinaciones sin llamar a ningún modelo."),
    ] = False,
    forzar_indice: Annotated[
        bool,
        typer.Option("--forzar-indice", help="Reconstruye los índices aunque estén vigentes."),
    ] = False,
    max_casos: Annotated[
        int | None,
        typer.Option("--max-casos", help="Limita el número de casos del golden set."),
    ] = None,
    sin_juez: Annotated[
        bool,
        typer.Option("--sin-juez", help="Desactiva el juez de fidelidad."),
    ] = False,
) -> None:
    """Ejecuta el barrido, escribe el informe y publica la página HTML."""

    try:
        sweep = load_config(config)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]configuración inválida:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    updates: dict[str, object] = {}
    if salida is not None:
        updates["output"] = salida
    if max_casos is not None:
        updates["max_cases"] = max_casos
    if sin_juez:
        updates["judge"] = False
    if updates:
        sweep = sweep.model_copy(update=updates)

    runs = sweep.expand()
    if seco:
        console.print(f"[bold]{len(runs)} ejecuciones[/bold] en {config}")
        for run in runs:
            console.print(f"  · {run.id}")
        return

    base = load_settings()

    def chat_factory(model: ModelConfig):  # type: ignore[no-untyped-def]
        return build_provider(_settings_for(base, model))

    def embedder_factory(model: ModelConfig):  # type: ignore[no-untyped-def]
        return build_embedding_provider(_settings_for(base, model))

    def store_factory(key: str):  # type: ignore[no-untyped-def]
        return ChromaStore(sweep.cache_dir / key, "documentos")

    try:
        report = asyncio.run(
            run_sweep(
                sweep,
                base_settings=base,
                chat_factory=chat_factory,
                embedder_factory=embedder_factory,
                store_factory=store_factory,
                judge_factory=chat_factory,
                force_index=forzar_indice,
            )
        )
    except Exception as exc:  # Frontera de la CLI
        console.print(f"[red]el barrido falló:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    payload = report.to_dict()
    charts = _publish(payload, sweep.output)
    _print_summary(report)
    console.print(f"\nJSON: [cyan]{sweep.output}[/cyan]")
    console.print(f"Markdown: [cyan]{sweep.output.with_suffix('.md')}[/cyan]")
    console.print(f"HTML: [cyan]{sweep.output.parent / 'index.html'}[/cyan]")
    if charts:
        console.print(f"Gráficos: {len(charts)} en [cyan]{sweep.output.parent}[/cyan]")


@app.command()
def informe(
    datos: Annotated[
        Path,
        typer.Option("--datos", "-d", help="Informe JSON generado por el barrido."),
    ] = Path("reports/sweep.json"),
    salida: Annotated[
        Path,
        typer.Option("--salida", "-o", help="Carpeta donde publicar Markdown y HTML."),
    ] = Path("reports"),
) -> None:
    """Regenera Markdown, gráficos y HTML desde un informe JSON."""

    try:
        payload = load_payload(datos)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]no se pudo leer el informe:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    charts = plot_charts(payload, salida)
    write_markdown(payload, salida / "informe.md")
    write_html(payload, salida, charts)
    console.print(f"Markdown: [cyan]{salida / 'informe.md'}[/cyan]")
    console.print(f"HTML: [cyan]{salida / 'index.html'}[/cyan]")
    console.print(f"Gráficos: {len(charts)} en [cyan]{salida}[/cyan]")


@app.command()
def comparar(
    datos: Annotated[
        Path,
        typer.Option("--datos", "-d", help="Informe JSON generado por el barrido."),
    ] = Path("reports/sweep.json"),
    metrica: Annotated[
        str,
        typer.Option("--metrica", "-m", help="Métrica para ordenar."),
    ] = "f1_tokens",
    ascendente: Annotated[
        bool,
        typer.Option("--ascendente", help="Ordena de menor a mayor (útil para latencia)."),
    ] = False,
) -> None:
    """Compara las ejecuciones de un informe por una métrica."""

    try:
        payload = load_payload(datos)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]no se pudo leer el informe:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    runs = [run for run in payload.get("runs", []) if isinstance(run, dict)]
    if not runs:
        console.print("[yellow]el informe no contiene ejecuciones[/yellow]")
        raise typer.Exit(code=1)

    def value(run: dict[str, object]) -> float:
        metrics = run.get("metricas", {})
        if not isinstance(metrics, dict):
            return 0.0
        try:
            return float(metrics.get(metrica, 0.0))
        except (TypeError, ValueError):
            return 0.0

    runs.sort(key=value, reverse=not ascendente)
    table = Table(title=f"Ranking por {metrica}")
    table.add_column("#", justify="right")
    table.add_column("Ejecución", overflow="fold")
    table.add_column(metrica, justify="right")

    for position, run in enumerate(runs, start=1):
        table.add_row(str(position), str(run.get("id", "—")), f"{value(run):.4f}")
    console.print(table)


if __name__ == "__main__":
    app()
