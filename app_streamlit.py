"""Demo web del banco de evaluación.

Lee los informes JSON generados por la CLI y los presenta sin volver a llamar a
ningún modelo. La demo es de solo lectura: los resultados que se publican son
exactamente los del informe reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

REPORT_LABELS = {
    "principal": "Comparación de modelos y top_k",
    "prompts": "Comparación de prompts",
    "juez": "Auditoría de alucinaciones",
    "openrouter": "Modelo en la nube (OpenRouter)",
}


def _available_reports() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in REPORT_LABELS:
        candidate = REPORTS / name / "sweep.json"
        if candidate.exists():
            found[name] = candidate
    return found


@st.cache_data(show_spinner=False)
def load_report(path: str, mtime: float) -> dict[str, Any]:
    del mtime  # forma parte de la clave de caché
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "runs" not in payload:
        raise ValueError(f"El informe no tiene la forma esperada: {path}")
    return payload


def _runs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [run for run in payload.get("runs", []) if isinstance(run, dict)]


def _metrics(run: dict[str, Any]) -> dict[str, float]:
    raw = run.get("metricas", {})
    if not isinstance(raw, dict):
        return {}
    values: dict[str, float] = {}
    for key, value in raw.items():
        try:
            values[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return values


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f} %"


def _seconds(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"


def _cost(value: float | None) -> str:
    if value is None:
        return "—"
    return "local" if value == 0 else f"${value:.4f}"


def _table_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        metrics = _metrics(run)
        rows.append(
            {
                "Ejecución": str(run.get("id", "—")),
                "Recall@k": metrics.get("recall_at_k"),
                "MRR": metrics.get("mrr"),
                "F1 tokens": metrics.get("f1_tokens"),
                "Alucinación": metrics.get("tasa_alucinacion"),
                "p50 (ms)": metrics.get("latencia_p50_ms"),
                "p95 (ms)": metrics.get("latencia_p95_ms"),
                "Tokens": metrics.get("tokens_totales"),
                "Coste (USD)": metrics.get("coste_usd"),
                "Errores": metrics.get("errores"),
            }
        )
    return rows


def _summary_cards(runs: list[dict[str, Any]]) -> None:
    if not runs:
        return
    best_f1 = max(runs, key=lambda run: _metrics(run).get("f1_tokens", 0.0))
    best_recall = max(runs, key=lambda run: _metrics(run).get("recall_at_k", 0.0))
    fastest = min(
        runs,
        key=lambda run: _metrics(run).get("latencia_p95_ms", float("inf")),
    )
    judged = [run for run in runs if "tasa_alucinacion" in _metrics(run)]
    columns = st.columns(4)
    columns[0].metric(
        "Mejor F1",
        _percent(_metrics(best_f1).get("f1_tokens")),
        help=str(best_f1.get("id", "")),
    )
    columns[1].metric(
        "Mejor recall",
        _percent(_metrics(best_recall).get("recall_at_k")),
        help=str(best_recall.get("id", "")),
    )
    columns[2].metric(
        "p95 más bajo",
        _seconds(_metrics(fastest).get("latencia_p95_ms")),
        help=str(fastest.get("id", "")),
    )
    if judged:
        best = min(judged, key=lambda run: _metrics(run).get("tasa_alucinacion", 1.0))
        columns[3].metric(
            "Menor alucinación",
            _percent(_metrics(best).get("tasa_alucinacion")),
            help=str(best.get("id", "")),
        )
    else:
        columns[3].metric("Alucinación", "sin juez")


def _case_view(case: dict[str, Any]) -> None:
    metrics = _metrics(case)
    judge = case.get("juez")
    title = (
        f"{case.get('id', '—')} · F1 {_percent(metrics.get('f1_tokens'))} · "
        f"{_seconds(metrics.get('latencia_ms'))}"
    )
    with st.expander(title):
        st.markdown(f"**Pregunta:** {case.get('pregunta', '—')}")
        st.markdown("**Respuesta generada**")
        st.write(case.get("respuesta", "—"))

        st.markdown("**Referencia**")
        st.write(case.get("referencia", "—"))

        st.markdown("**Fuentes recuperadas**")
        sources = case.get("fuentes", [])
        if isinstance(sources, list) and sources:
            for source in sources:
                if not isinstance(source, dict):
                    continue
                st.markdown(
                    f"- **{source.get('titulo', '—')}** "
                    f"(`{source.get('fuente', '—')}`) · "
                    f"distancia {source.get('distancia', '—')}"
                )
        else:
            st.caption("Sin fuentes recuperadas.")

        if isinstance(judge, dict):
            st.markdown("**Veredicto del juez**")
            st.caption(
                f"{judge.get('soportadas', 0)}/{judge.get('total', 0)} "
                f"afirmaciones soportadas · "
                f"{_percent(float(judge.get('tasa_alucinacion', 0.0)))} de alucinación"
            )
            for claim in judge.get("afirmaciones", []):
                if not isinstance(claim, dict):
                    continue
                icon = "✅" if claim.get("soportada") else "❌"
                st.markdown(f"{icon} {claim.get('texto', '')}")
            if judge.get("error"):
                st.warning(f"El juez devolvió un error: {judge['error']}")

        if case.get("error"):
            st.error(f"Error del caso: {case['error']}")


def main() -> None:
    st.set_page_config(
        page_title="Evaluación RAG",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Evaluación RAG")
    st.caption(
        "Barrido reproducible de recuperación, generación, citas, alucinaciones, "
        "latencia y coste. Los datos se leen de los informes JSON versionados."
    )

    available = _available_reports()
    if not available:
        st.warning(
            "No hay informes en `reports/`. Ejecuta "
            "`uv run evaluacion-rag barrido --config configs/rapido.yaml` "
            "para generar el primero."
        )
        st.stop()

    with st.sidebar:
        st.header("Informe")
        selected = st.selectbox(
            "Conjunto de resultados",
            options=list(available),
            format_func=lambda name: REPORT_LABELS.get(name, name),
        )
        metric = st.selectbox(
            "Ordenar por",
            options=["f1_tokens", "recall_at_k", "mrr", "latencia_p95_ms", "coste_usd"],
            format_func=lambda name: {
                "f1_tokens": "F1 de tokens",
                "recall_at_k": "Recall@k",
                "mrr": "MRR",
                "latencia_p95_ms": "Latencia p95",
                "coste_usd": "Coste",
            }.get(name, name),
        )
        descending = st.toggle("Mayor primero", value=metric != "latencia_p95_ms")
        st.divider()
        st.caption(
            "El coste usa los precios declarados en el YAML. Los modelos locales "
            "se ejecutan con Ollama y cuestan 0."
        )

    path = available[selected]
    payload = load_report(str(path), path.stat().st_mtime)
    runs = sorted(
        _runs(payload),
        key=lambda run: _metrics(run).get(metric, 0.0),
        reverse=descending,
    )

    st.caption(
        f"Generado: {payload.get('generado_en', '—')} · "
        f"Dataset: `{payload.get('dataset', '—')}` · "
        f"Documentos: `{payload.get('documentos', '—')}` · "
        f"{len(runs)} ejecuciones"
    )

    _summary_cards(runs)

    comparison, cases, charts, method = st.tabs(
        ["Comparación", "Casos", "Gráficos", "Metodología"]
    )

    with comparison:
        st.subheader("Tabla comparativa")
        st.dataframe(
            _table_rows(runs),
            hide_index=True,
            width="stretch",
            column_config={
                "Recall@k": st.column_config.ProgressColumn(
                    "Recall@k", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "MRR": st.column_config.ProgressColumn(
                    "MRR", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "F1 tokens": st.column_config.ProgressColumn(
                    "F1 tokens", min_value=0.0, max_value=1.0, format="%.3f"
                ),
                "Alucinación": st.column_config.NumberColumn(
                    "Alucinación", format="percent"
                ),
                "p50 (ms)": st.column_config.NumberColumn("p50", format="%.0f ms"),
                "p95 (ms)": st.column_config.NumberColumn("p95", format="%.0f ms"),
                "Tokens": st.column_config.NumberColumn("Tokens", format="%.0f"),
                "Coste (USD)": st.column_config.NumberColumn("Coste", format="$%.4f"),
            },
        )
        st.caption(
            "Recall@k y MRR miden la recuperación. F1 mide la generación. "
            "La alucinación solo aparece en los barridos que activan el juez."
        )

    with cases:
        if not runs:
            st.info("Este informe no contiene ejecuciones.")
        else:
            chosen = st.selectbox(
                "Ejecución",
                options=[str(run.get("id", "—")) for run in runs],
            )
            run = next(run for run in runs if str(run.get("id", "—")) == chosen)
            metrics = _metrics(run)
            left, right, third = st.columns(3)
            left.metric("F1 tokens", _percent(metrics.get("f1_tokens")))
            right.metric("Recall@k", _percent(metrics.get("recall_at_k")))
            third.metric("p95", _seconds(metrics.get("latencia_p95_ms")))

            raw_cases = run.get("casos", [])
            if isinstance(raw_cases, list):
                for case in raw_cases:
                    if isinstance(case, dict):
                        _case_view(case)

    with charts:
        images = sorted(path.parent.glob("*.png"))
        if not images:
            st.info("Este informe no tiene gráficos.")
        for image in images:
            st.image(str(image), caption=image.stem.replace("_", " "), width="stretch")

    with method:
        st.markdown(
            """
### Qué mide cada cosa

- **Recall@k**: proporción de casos cuya fuente esperada aparece entre los `k`
  fragmentos recuperados.
- **MRR**: media del inverso de la posición de la primera fuente correcta.
- **F1 de tokens**: solapamiento entre la respuesta y la referencia. Penaliza
  respuestas largas y el parafraseo agresivo, así que se lee junto al resto.
- **Citas**: proporción de citas que apuntan a una fuente existente y proporción
  de frases con al menos una cita válida.
- **Alucinación**: el juez divide la respuesta en afirmaciones y marca cuáles no
  están respaldadas por el contexto recuperado.
- **Latencia**: incluye embedding de la pregunta, recuperación y generación.
- **Coste**: se calcula con los precios declarados en el YAML; los modelos locales
  cuestan 0.

### Límites

El golden set tiene 10 casos y el corpus 4 documentos. Sirve para comparar
configuraciones entre sí, no para afirmar calidad absoluta. El juez es un modelo
local: cuando juzga respuestas de sí mismo puede tener sesgo de autocomplacencia.
"""
        )


if __name__ == "__main__":
    main()
