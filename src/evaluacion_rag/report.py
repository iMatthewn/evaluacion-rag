"""Informes del barrido: JSON, Markdown, gráficos y una página HTML estática.

El JSON es la fuente de verdad. Markdown y HTML se regeneran a partir de él, de modo
que publicar resultados no depende de volver a ejecutar los modelos.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Payload = dict[str, Any]
_COLORS = ["#2563eb", "#0f766e", "#b45309", "#7c3aed", "#be123c", "#475569"]


def write_json(payload: Payload, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_payload(path: Path) -> Payload:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el informe: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "runs" not in payload:
        raise ValueError(f"El informe no tiene la forma esperada: {path}")
    return payload


def _runs(payload: Payload) -> list[dict[str, Any]]:
    runs = payload.get("runs", [])
    return [run for run in runs if isinstance(run, dict)]


def _metric(run: dict[str, Any], name: str) -> float:
    metrics = run.get("metricas", {})
    value = metrics.get(name, 0.0) if isinstance(metrics, dict) else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _rate(value: float) -> str:
    return f"{value * 100:.1f} %"


def _latency(value: float) -> str:
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"


def _cost(value: float) -> str:
    return "local" if value == 0 else f"${value:.4f}"


def _short_id(run: dict[str, Any]) -> str:
    return str(run.get("id", "sin-id"))


def _label(run: dict[str, Any]) -> str:
    return _short_id(run).replace("__", "\n")


def _sorted_runs(payload: Payload, metric: str = "f1_tokens") -> list[dict[str, Any]]:
    return sorted(_runs(payload), key=lambda run: _metric(run, metric), reverse=True)


def render_markdown(payload: Payload) -> str:
    runs = _sorted_runs(payload)
    lines: list[str] = [
        "# Informe de evaluación RAG",
        "",
        f"- **Generado:** {payload.get('generado_en', '—')}",
        f"- **Dataset:** `{payload.get('dataset', '—')}`",
        f"- **Documentos:** `{payload.get('documentos', '—')}`",
        f"- **Ejecuciones:** {len(runs)}",
        "",
        "## Comparación",
        "",
        "| Ejecución | Recall@k | MRR | F1 tokens | Alucinación | p50 | p95 | Tokens | Coste |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for run in runs:
        has_judge = "tasa_alucinacion" in (run.get("metricas") or {})
        hallucination = _rate(_metric(run, "tasa_alucinacion")) if has_judge else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{_short_id(run)}`",
                    _rate(_metric(run, "recall_at_k")),
                    _rate(_metric(run, "mrr")),
                    _rate(_metric(run, "f1_tokens")),
                    hallucination,
                    _latency(_metric(run, "latencia_p50_ms")),
                    _latency(_metric(run, "latencia_p95_ms")),
                    f"{_metric(run, 'tokens_totales'):.0f}",
                    _cost(_metric(run, "coste_usd")),
                ]
            )
            + " |"
        )

    if runs:
        best = runs[0]
        lines.extend(
            [
                "",
                "## Mejor configuración",
                "",
                f"`{_short_id(best)}` con F1 de tokens {_rate(_metric(best, 'f1_tokens'))}, "
                f"recall@k {_rate(_metric(best, 'recall_at_k'))} y latencia p95 "
                f"{_latency(_metric(best, 'latencia_p95_ms'))}.",
                "",
            ]
        )

        cases = best.get("casos", [])
        if isinstance(cases, list) and cases:
            lines.extend(
                [
                    "### Casos de la mejor ejecución",
                    "",
                    "| Caso | F1 | Citas válidas | Latencia | Respuesta |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for case in cases:
                if not isinstance(case, dict):
                    continue
                metrics = case.get("metricas", {})
                answer = str(case.get("respuesta", "")).replace("|", "\\|")
                answer = answer.replace("\n", " ")[:120]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            f"`{case.get('id', '—')}`",
                            _rate(float(metrics.get("f1_tokens", 0.0))),
                            _rate(float(metrics.get("validez_citas", 0.0))),
                            _latency(float(metrics.get("latencia_ms", 0.0))),
                            answer + ("…" if len(answer) >= 120 else ""),
                        ]
                    )
                    + " |"
                )
            lines.append("")

    lines.extend(
        [
            "## Cómo leerlo",
            "",
            "- **Recall@k** y **MRR** miden la recuperación: si la fuente correcta entra en el",
            "  contexto y en qué posición.",
            "- **F1 tokens** mide la generación; el exact match se incluye en el JSON pero suele",
            "  ser 0 porque el modelo parafrasea.",
            "- **Alucinación** es la proporción de afirmaciones que el juez no encuentra",
            "  respaldadas por el contexto. Solo aparece si el barrido activó el juez.",
            "- **Latencia** incluye embedding, recuperación y generación. **Coste** usa los",
            "  precios declarados en la configuración; los modelos locales cuestan 0.",
            "",
        ]
    )
    return "\n".join(lines)


def write_markdown(payload: Payload, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(payload), encoding="utf-8")
    return path


def _bar_chart(
    runs: list[dict[str, Any]],
    metric: str,
    title: str,
    ylabel: str,
    path: Path,
    *,
    percent: bool = True,
) -> Path | None:
    values = [_metric(run, metric) for run in runs]
    if not any(values):
        return None

    labels = [_label(run) for run in runs]
    colors = [_COLORS[index % len(_COLORS)] for index in range(len(runs))]
    figure, axis = plt.subplots(figsize=(max(8, len(runs) * 1.6), 5))
    bars = axis.bar(range(len(runs)), values, color=colors)
    axis.set_title(title, fontsize=13, fontweight="bold")
    axis.set_ylabel(ylabel)
    axis.set_xticks(range(len(runs)))
    axis.set_xticklabels(labels, rotation=0, fontsize=7)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)

    for bar, value in zip(bars, values, strict=True):
        text = f"{value * 100:.1f}%" if percent else f"{value:.0f}"
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            text,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_charts(payload: Payload, out_dir: Path) -> list[Path]:
    """Genera los gráficos disponibles y devuelve sus rutas."""

    out_dir.mkdir(parents=True, exist_ok=True)
    runs = _sorted_runs(payload)
    if not runs:
        return []

    charts: list[Path] = []
    f1 = _bar_chart(
        runs,
        "f1_tokens",
        "F1 de tokens por ejecución",
        "F1",
        out_dir / "f1_por_ejecucion.png",
    )
    if f1:
        charts.append(f1)

    latency = _bar_chart(
        runs,
        "latencia_p95_ms",
        "Latencia p95 por ejecución",
        "milisegundos",
        out_dir / "latencia_p95_por_ejecucion.png",
        percent=False,
    )
    if latency:
        charts.append(latency)

    if any("tasa_alucinacion" in (run.get("metricas") or {}) for run in runs):
        hallucination = _bar_chart(
            runs,
            "tasa_alucinacion",
            "Tasa de alucinación por ejecución",
            "afirmaciones sin soporte",
            out_dir / "alucinacion_por_ejecucion.png",
        )
        if hallucination:
            charts.append(hallucination)

    return charts


def _image_tag(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{encoded}">'


def _case_html(case: dict[str, Any]) -> str:
    metrics = case.get("metricas", {})
    judge = case.get("juez")
    sources = case.get("fuentes", [])
    source_items = "".join(
        f"<li><strong>{html.escape(str(source.get('titulo', '')))}</strong> "
        f"({html.escape(str(source.get('fuente', '')))}) · "
        f"distancia {source.get('distancia', '—')}</li>"
        for source in sources
        if isinstance(source, dict)
    )
    judge_html = ""
    if isinstance(judge, dict):
        claims = judge.get("afirmaciones", [])
        claim_items = "".join(
            f"<li class=\"{'ok' if claim.get('soportada') else 'bad'}\">"
            f"{html.escape(str(claim.get('texto', '')))}</li>"
            for claim in claims
            if isinstance(claim, dict)
        )
        judge_html = (
            f"<p><strong>Juez:</strong> {judge.get('soportadas', 0)}/"
            f"{judge.get('total', 0)} afirmaciones soportadas "
            f"({_rate(float(judge.get('tasa_alucinacion', 0.0)))} de alucinación)</p>"
            f"<ul class=\"claims\">{claim_items}</ul>"
        )

    return (
        "<details class=\"case\">"
        f"<summary><code>{html.escape(str(case.get('id', '')))}</code> · "
        f"F1 {_rate(float(metrics.get('f1_tokens', 0.0)))} · "
        f"{_latency(float(metrics.get('latencia_ms', 0.0)))}</summary>"
        f"<p class=\"question\">{html.escape(str(case.get('pregunta', '')))}</p>"
        f"<p class=\"answer\">{html.escape(str(case.get('respuesta', '')))}</p>"
        f"<p><strong>Fuentes:</strong></p><ul>{source_items}</ul>"
        f"{judge_html}"
        "</details>"
    )


def _run_row(run: dict[str, Any]) -> str:
    metrics = run.get("metricas") or {}
    hallucination = (
        _rate(_metric(run, "tasa_alucinacion"))
        if isinstance(metrics, dict) and "tasa_alucinacion" in metrics
        else "—"
    )
    return (
        "<tr>"
        f"<td><code>{html.escape(_short_id(run))}</code></td>"
        f"<td>{_rate(_metric(run, 'recall_at_k'))}</td>"
        f"<td>{_rate(_metric(run, 'mrr'))}</td>"
        f"<td>{_rate(_metric(run, 'f1_tokens'))}</td>"
        f"<td>{hallucination}</td>"
        f"<td>{_latency(_metric(run, 'latencia_p50_ms'))}</td>"
        f"<td>{_latency(_metric(run, 'latencia_p95_ms'))}</td>"
        f"<td>{_metric(run, 'tokens_totales'):.0f}</td>"
        f"<td>{_cost(_metric(run, 'coste_usd'))}</td>"
        "</tr>"
    )


def render_html(payload: Payload, charts: list[Path] | None = None) -> str:
    runs = _sorted_runs(payload)
    best = runs[0] if runs else None
    rows = "".join(_run_row(run) for run in runs)
    chart_html = "".join(f"<section>{_image_tag(path)}</section>" for path in charts or [])
    cases_html = ""
    if best is not None:
        cases = best.get("casos", [])
        if isinstance(cases, list):
            cases_html = "".join(
                _case_html(case) for case in cases if isinstance(case, dict)
            )

    best_f1 = _rate(_metric(best, "f1_tokens")) if best else "—"
    best_latency = _latency(_metric(best, "latencia_p95_ms")) if best else "—"
    best_hallucination = (
        _rate(_metric(best, "tasa_alucinacion"))
        if best and "tasa_alucinacion" in (best.get("metricas") or {})
        else "—"
    )

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe de evaluación RAG</title>
<style>
  :root {{ color-scheme: light; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --accent:#2563eb; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }}
  body {{ color:var(--ink); background:#f8fafc; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 48px 24px 80px; }}
  h1 {{ font-size: 2.1rem; margin: 0 0 8px; letter-spacing: -0.02em; }}
  h2 {{ margin-top: 40px; font-size: 1.35rem; }}
  p.lead {{ color: var(--muted); margin: 0 0 8px; }}
  .meta {{ color: var(--muted); font-size: .9rem; }}
  .cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:16px; margin:28px 0; }}
  .card {{ background:white; border:1px solid var(--line); border-radius:14px; padding:18px; }}
  .card span {{ display:block; color:var(--muted); font-size:.8rem; text-transform:uppercase; letter-spacing:.08em; }}
  .card strong {{ display:block; font-size:1.7rem; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; background:white; border:1px solid var(--line); border-radius:12px; overflow:hidden; font-size:.88rem; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; }}
  th {{ background:#f1f5f9; font-size:.78rem; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }}
  tr:last-child td {{ border-bottom:none; }}
  code {{ font-family: ui-monospace, "Cascadia Code", monospace; font-size:.82em; }}
  section {{ margin:22px 0; background:white; border:1px solid var(--line); border-radius:14px; padding:12px; }}
  section img {{ width:100%; height:auto; display:block; }}
  details.case {{ background:white; border:1px solid var(--line); border-radius:12px; padding:14px 18px; margin:10px 0; }}
  details.case summary {{ cursor:pointer; font-weight:600; }}
  .question {{ color:var(--muted); }}
  .answer {{ white-space:pre-wrap; }}
  ul.claims li.ok::marker {{ color:#15803d; }}
  ul.claims li.bad::marker {{ color:#b91c1c; }}
  footer {{ margin-top:48px; color:var(--muted); font-size:.82rem; }}
</style>
</head>
<body>
<main>
  <h1>Informe de evaluación RAG</h1>
  <p class="lead">Barrido reproducible de recuperación, generación, citas, alucinaciones, latencia y coste.</p>
  <p class="meta">Generado: {html.escape(str(payload.get('generado_en', '—')))} · Dataset: <code>{html.escape(str(payload.get('dataset', '—')))}</code></p>
  <div class="cards">
    <div class="card"><span>Mejor F1</span><strong>{best_f1}</strong></div>
    <div class="card"><span>Latencia p95</span><strong>{best_latency}</strong></div>
    <div class="card"><span>Alucinación</span><strong>{best_hallucination}</strong></div>
    <div class="card"><span>Ejecuciones</span><strong>{len(runs)}</strong></div>
  </div>
  <h2>Comparación</h2>
  <table>
    <thead><tr><th>Ejecución</th><th>Recall@k</th><th>MRR</th><th>F1</th><th>Alucinación</th><th>p50</th><th>p95</th><th>Tokens</th><th>Coste</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
  <h2>Gráficos</h2>
  {chart_html}
  <h2>Casos de la mejor ejecución</h2>
  {cases_html}
  <footer>Generado por <code>evaluacion-rag</code>. Los modelos locales se ejecutan con Ollama; el coste mostrado usa los precios declarados en la configuración.</footer>
</main>
</body>
</html>
"""


def write_html(payload: Payload, out_dir: Path, charts: list[Path] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.html"
    path.write_text(render_html(payload, charts), encoding="utf-8")
    return path
