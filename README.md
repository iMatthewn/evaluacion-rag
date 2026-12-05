# evaluacion-rag

[![CI](https://github.com/iMatthewn/evaluacion-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/iMatthewn/evaluacion-rag/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Banco de evaluación reproducible para sistemas RAG. Compara configuraciones de
recuperación y generación, mide citas y alucinaciones, y publica los resultados en
JSON, Markdown, gráficos y una página HTML que se puede abrir sin servidor.

Este es el **Proyecto 2** del portafolio. Reutiliza el Proyecto 1
([`asistente-rag`](https://github.com/iMatthewn/asistente-rag)) como librería y le
añade la capa de experimentación.

**Demo pública:** [imatthewn.github.io/evaluacion-rag](https://imatthewn.github.io/evaluacion-rag/)

![Portada pública del informe](docs/portada.jpeg)

## El problema

Construir un RAG es fácil. Saber si el cambio que acabas de hacer lo mejoró, no.
Un cambio en el tamaño de fragmento puede mejorar el recall y empeorar la latencia.
Un prompt más estricto puede reducir las alucinaciones y bajar el F1. Sin un banco
de pruebas, cada decisión se toma por intuición y la última demo bonita gana.

Este proyecto convierte esa discusión en una tabla:

- ejecuta el mismo golden set contra varias configuraciones;
- separa los fallos de recuperación de los de generación;
- audita las citas y las afirmaciones sin respaldo;
- mide latencia y coste con la misma unidad;
- guarda cada respuesta para poder revisarla después.

## Qué mide

| Métrica | Qué responde |
| --- | --- |
| `recall_at_k` | ¿La fuente correcta entra en el contexto? |
| `mrr` | ¿En qué posición aparece la primera fuente correcta? |
| `tasa_fuente_correcta` | ¿La fuente esperada está entre las recuperadas? |
| `coincidencia_exacta` | ¿La respuesta copia la referencia? |
| `f1_tokens` | ¿Cuánto se solapa la respuesta con la referencia? |
| `validez_citas` | ¿Las citas apuntan a fuentes que existen? |
| `cobertura_citas` | ¿Cada frase tiene al menos una cita válida? |
| `tasa_alucinacion` | ¿Qué proporción de afirmaciones no respalda el contexto? |
| `latencia_p50` / `p95` | ¿Cuánto tarda el usuario en recibir la respuesta? |
| `coste_usd` | ¿Cuánto cuesta una ejecución con los precios declarados? |

El detalle de cada métrica y sus límites está en
[`docs/adr/0002-metricas-y-juez.md`](docs/adr/0002-metricas-y-juez.md).

## Arquitectura

```text
configs/*.yaml
      │
      ▼
expansión del barrido ──► índice cacheado por (chunking + embeddings)
      │
      ▼
por caso: embedding → recuperación top_k → generación → citas
      │                                      └─ juez de fidelidad opcional
      ▼
agregación ──► sweep.json (fuente de verdad)
      ├──► sweep.md
      ├──► gráficos PNG
      ├──► index.html autocontenido
      └──► demo Streamlit
```

El índice se reutiliza entre ejecuciones si los documentos y el modelo de
embeddings no cambian. Un manifiesto con el hash de los documentos evita usar un
índice obsoleto. El flujo completo y los modos de fallo están en
[`docs/arquitectura.md`](docs/arquitectura.md).

## Resultados

Los informes publicados se generaron con Ollama en local, un corpus de 4 documentos
y un golden set de 10 preguntas. Cada informe incluye todas las respuestas y los
veredictos del juez.

### Modelos y `top_k`

Todas las configuraciones usan el prompt `estricto`, el mismo índice de 12
fragmentos y 10 casos. La recuperación está saturada: **todas** alcanzan recall@k
100 % y MRR 85 %. La diferencia está en la generación, las citas y la latencia.

| Modelo | `top_k` | Recall@k | MRR | F1 tokens | Cobertura citas | p50 | p95 | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen2.5-coder:7b` | 6 | 100.0 % | 85.0 % | **43.1 %** | 82.3 % | 8.21 s | 24.29 s | 14 603 |
| `qwen2.5-coder:7b` | 4 | 100.0 % | 85.0 % | 38.4 % | 82.3 % | 8.29 s | 22.46 s | 11 039 |
| `llama3.1:8b` | 4 | 100.0 % | 85.0 % | 36.2 % | 91.7 % | 8.00 s | **8.79 s** | 11 020 |
| `qwen2.5-coder:7b` | 2 | 100.0 % | 85.0 % | 35.5 % | 84.5 % | 5.81 s | 24.59 s | **6 713** |
| `llama3.1:8b` | 6 | 100.0 % | 85.0 % | 32.7 % | **93.3 %** | 9.84 s | 14.98 s | 14 777 |
| `llama3.1:8b` | 2 | 100.0 % | 85.0 % | 30.1 % | 81.5 % | **4.94 s** | 14.11 s | 6 807 |

Lectura:

- **`top_k` no mejora el recall en este corpus.** La fuente correcta ya está entre
  las dos primeras. Subir `k` añade contexto, tokens y latencia sin recuperar nada
  nuevo; en `llama3.1` el F1 sube de 30.1 % a 36.2 % al pasar de `k=2` a `k=4` y
  vuelve a bajar a 32.7 % con `k=6`.
- **El mejor F1 es `qwen2.5-coder` con `k=6` (43.1 %)**, pero su p95 es 24.3 s y su
  cobertura de citas 82.3 %. Para una demo interactiva, `llama3.1` con `k=4`
  ofrece 36.2 % de F1 con p95 de 8.8 s.
- **La cobertura de citas no sigue al F1.** `llama3.1` cita más frases (91.7 %)
  aunque escriba respuestas menos parecidas a la referencia. Son dos objetivos
  distintos y el informe los muestra por separado.
- **La misma configuración no es bit a bit determinista.** `llama3.1 · k=4 ·
  estricto` aparece con F1 36.2 % en este barrido y 36.4 % en el de prompts. La
  diferencia es ruido de muestreo de Ollama a temperatura 0; por eso las
  comparaciones se hacen dentro del mismo informe.

### Prompts

Mismo modelo (`llama3.1:8b`), mismo índice y `top_k=4`. Solo cambia la instrucción
de sistema.

| Prompt | Qué pide | F1 tokens | Cobertura citas | p50 | p95 | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| `conciso` | Una frase, menos de 40 palabras, una sola cita | **50.5 %** | **100.0 %** | **7.14 s** | **8.70 s** | 10 588 |
| `estricto` | Máximo tres frases, sin copiar el contexto | 36.4 % | 91.7 % | 7.98 s | 16.06 s | 11 015 |
| `abierto` | Sin límite de longitud, citas por afirmación | 30.6 % | 73.3 % | 8.60 s | 17.72 s | 10 992 |

El prompt `conciso` gana en las tres dimensiones: **+19.9 puntos de F1** sobre
`abierto` y **+41 % relativo** sobre el F1 de 35.8 % del Proyecto 1. La ganancia no
es solo brevedad: la cobertura de citas pasa de 73.3 % a 100 %, así que cada frase
de la respuesta queda respaldada. `abierto` imita el prompt v1 que en el Proyecto 1
provocaba respuestas largas y copia del contexto; aquí vuelve a quedar último.

### Alucinaciones

El juez `llama3.1:8b` revisó las 10 respuestas de `llama3.1 · k=4 · estricto`.
Dividió cada respuesta en afirmaciones atómicas y comprobó si el contexto las
respaldaba.

| Métrica | Valor |
| --- | --- |
| Afirmaciones por caso | 2.6 |
| Tasa de soporte | 80.0 % |
| Tasa de alucinación | **20.0 %** |
| Errores del juez | 0 |

Uno de cada cinco afirmaciones no quedó respaldado por el contexto. Algunos
ejemplos reales del informe:

- *«Estos componentes están descritos en el documento "Componentes 1" de la fuente
  [4]»*: el modelo inventa un título que no está en el contexto.
- *«La generación domina el tiempo y la búsqueda suele ser de milisegundos»*: es
  plausible, pero el fragmento recuperado no lo dice.
- *«Cada modelo convierte los fragmentos en vectores numéricos de manera
  diferente»*: el contexto afirma que los vectores no son comparables, no explica
  el mecanismo.

El juez también puede ser demasiado estricto con inferencias directas. Por eso el
informe guarda cada veredicto y cada fuente: la tasa es un punto de partida para
revisar, no una sentencia automática.

> La latencia del informe del juez (p50 16.6 s) incluye la llamada al juez y no es
> comparable con la del barrido principal. El F1 de esa fila (36.2 %) sí es
> comparable, porque se calcula solo sobre la respuesta.

### Cómo leer estos números

- El **recall** es alto porque el corpus es pequeño y las preguntas comparten
  vocabulario con los documentos. Un corpus real necesitaría un golden set más
  grande y preguntas adversariales.
- El **F1 de tokens** es bajo porque los modelos parafrasean y añaden detalle. No
  es un suspenso: es la limitación de comparar texto libre con una referencia
  corta. Se lee junto a recall, citas y alucinación.
- La **latencia** incluye embedding, recuperación y generación en esta máquina. No
  es comparable con la de un proveedor en la nube.
- El **coste** de los modelos locales es 0. El campo existe para que el mismo
  informe sirva con OpenRouter u OpenAI.

## Cómo ejecutarlo

### Requisitos

- Python 3.12 y [uv](https://docs.astral.sh/uv/).
- [Ollama](https://ollama.com/) con los modelos del experimento:

```bash
ollama pull llama3.1:8b
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

### Instalación

```bash
git clone https://github.com/iMatthewn/evaluacion-rag.git
cd evaluacion-rag
uv sync
cp .env.example .env
```

### Un barrido rápido

```bash
uv run evaluacion-rag barrido --config configs/rapido.yaml
```

Genera `reports/rapido/sweep.json`, `sweep.md`, `index.html` y los gráficos.

### Los barridos publicados

```bash
uv run evaluacion-rag barrido --config configs/principal.yaml
uv run evaluacion-rag barrido --config configs/prompts.yaml
uv run evaluacion-rag barrido --config configs/juez.yaml
```

| Configuración | Qué compara |
| --- | --- |
| `configs/rapido.yaml` | Humo: 3 casos, un modelo, un `top_k`. |
| `configs/principal.yaml` | Dos modelos × `top_k` 2, 4 y 6. |
| `configs/prompts.yaml` | Tres prompts con el mismo modelo e índice. |
| `configs/juez.yaml` | Un modelo con juez de fidelidad activado. |
| `configs/openrouter.yaml` | Ejemplo en la nube; requiere crédito en OpenRouter. |

### Regenerar la publicación desde un JSON

No hace falta volver a llamar a los modelos:

```bash
uv run evaluacion-rag informe --datos reports/principal/sweep.json --salida reports/principal
uv run evaluacion-rag comparar --datos reports/principal/sweep.json --metrica latencia_p95_ms --ascendente
```

### Demo

La versión publicada está en
[imatthewn.github.io/evaluacion-rag](https://imatthewn.github.io/evaluacion-rag/).
Para abrir la demo interactiva en local:

```bash
uv run streamlit run app_streamlit.py
```

La demo lee los informes de `reports/` y permite comparar ejecuciones, abrir cada
caso, ver las fuentes recuperadas y revisar las afirmaciones que el juez marcó como
no respaldadas.

## Docker

```bash
docker build -t evaluacion-rag .
docker run --rm evaluacion-rag --help
docker compose up demo
```

Para ejecutar un barrido dentro de Docker con el Ollama del host:

```bash
docker compose --profile eval run --rm evaluacion
```

En Linux, `compose.yaml` añade `host.docker.internal` mediante `extra_hosts`.

## Tests y CI

```bash
uv run ruff check .
uv run mypy
uv run pytest --cov=evaluacion_rag --cov-report=term-missing
```

- 60 tests offline con proveedores falsos y `MemoryStore`.
- Cobertura total del 92 %.
- `ruff` y `mypy` estricto limpios.
- La CI ejecuta lint, tipos, tests, un barrido en seco y construye la imagen Docker.

## Decisiones

- [ADR 0001 — Reutilizar el Proyecto 1 como librería](docs/adr/0001-reutilizar-proyecto-1.md)
- [ADR 0002 — Métricas deterministas y juez local](docs/adr/0002-metricas-y-juez.md)

## Limitaciones honestas

- El golden set tiene 10 casos y el corpus 4 documentos. Sirve para comparar
  configuraciones, no para certificar calidad absoluta.
- El juez es `llama3.1:8b`, el mismo modelo que uno de los candidatos. Cuando juzga
  sus propias respuestas puede tener sesgo de autocomplacencia; por eso el informe
  guarda cada veredicto y se puede revisar a mano.
- `qwen3.5:9b` no se incluyó en el barrido publicado porque es un modelo de
  razonamiento: con `max_tokens=512` agota el presupuesto pensando y devuelve texto
  vacío o agota el tiempo. Queda documentado como candidato para una ejecución con
  más presupuesto.
- La demo interactiva de Streamlit y el GIF de dos minutos siguen pendientes. El
  informe principal ya está publicado como página estática en GitHub Pages.
- Los modelos locales no permiten comparar coste real por token; el campo de coste
  se ejercita con la configuración de OpenRouter.

## Hoja de ruta

- Añadir preguntas adversariales y sin respuesta al golden set.
- Comparar `chunk_size` y `chunk_overlap`, no solo `top_k`.
- Ejecutar el mismo barrido contra OpenRouter y publicar la tabla de coste.
- Firmar los informes con la versión del corpus y el commit del código.
- Desplegar la demo en Streamlit Community Cloud.

## Licencia

MIT. Ver [`LICENSE`](LICENSE).
