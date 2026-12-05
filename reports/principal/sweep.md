# Informe de evaluación RAG

- **Generado:** 2026-12-05T00:02:35+00:00
- **Dataset:** `data\eval\golden.jsonl`
- **Documentos:** `data\raw`
- **Ejecuciones:** 6

## Comparación

| Ejecución | Recall@k | MRR | F1 tokens | Alucinación | p50 | p95 | Tokens | Coste |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c900-o150__ollama-qwen2-5-coder-7b__k6__estricto__r1` | 100.0 % | 85.0 % | 43.1 % | — | 8.21 s | 24.29 s | 14603 | local |
| `c900-o150__ollama-qwen2-5-coder-7b__k4__estricto__r1` | 100.0 % | 85.0 % | 38.4 % | — | 8.29 s | 22.46 s | 11039 | local |
| `c900-o150__ollama-llama3-1-8b__k4__estricto__r1` | 100.0 % | 85.0 % | 36.2 % | — | 8.00 s | 8.79 s | 11020 | local |
| `c900-o150__ollama-qwen2-5-coder-7b__k2__estricto__r1` | 100.0 % | 85.0 % | 35.5 % | — | 5.81 s | 24.59 s | 6713 | local |
| `c900-o150__ollama-llama3-1-8b__k6__estricto__r1` | 100.0 % | 85.0 % | 32.7 % | — | 9.84 s | 14.98 s | 14777 | local |
| `c900-o150__ollama-llama3-1-8b__k2__estricto__r1` | 100.0 % | 85.0 % | 30.1 % | — | 4.94 s | 14.11 s | 6807 | local |

## Mejor configuración

`c900-o150__ollama-qwen2-5-coder-7b__k6__estricto__r1` con F1 de tokens 43.1 %, recall@k 100.0 % y latencia p95 24.29 s.

### Casos de la mejor ejecución

| Caso | F1 | Citas válidas | Latencia | Respuesta |
| --- | --- | --- | --- | --- |
| `rag-001` | 30.2 % | 100.0 % | 22.01 s | RAG (Retrieval-Augmented Generation) es una arquitectura que combina un motor de búsqueda con un modelo de lenguaje, per… |
| `rag-002` | 14.0 % | 100.0 % | 26.16 s | Un sistema RAG tiene los siguientes componentes:  1. **Ingesta**: Se leen los documentos en bruto (PDF, Markdown, HTML, … |
| `rag-003` | 21.6 % | 100.0 % | 14.70 s | Un embedding es una representación vectorial de un texto [1]. El modelo de embeddings convierte una frase, un párrafo o … |
| `rag-004` | 41.9 % | 100.0 % | 8.78 s | El solapamiento entre fragmentos ayuda a evitar que una idea se corte justo en la frontera entre dos trozos, garantizand… |
| `rag-005` | 88.9 % | 100.0 % | 6.31 s | Recall@k mide la proporción de preguntas en las que la fuente correcta aparece entre los k fragmentos recuperados [1]. |
| `rag-006` | 68.6 % | 100.0 % | 7.64 s | El MRR (Mean Reciprocal Rank) mide el promedio del inverso de la posición de la primera fuente relevante en los resultad… |
| `rag-007` | 32.6 % | 100.0 % | 10.56 s | Para detectar una alucinación en RAG, se debe comprobar cada afirmación contra los fragmentos recuperados, utilizando un… |
| `rag-008` | 64.7 % | 100.0 % | 6.86 s | Cambiar el modelo de embeddings obliga a reconstruir el índice completo porque los vectores de modelos distintos no son … |
| `rag-009` | 0.0 % | 0.0 % | 5.36 s | No encuentro esa información en los documentos proporcionados. |
| `rag-010` | 69.0 % | 100.0 % | 5.82 s | El presupuesto habitual para la latencia total es responder en menos de tres segundos en el percentil 95 [1]. |

## Cómo leerlo

- **Recall@k** y **MRR** miden la recuperación: si la fuente correcta entra en el
  contexto y en qué posición.
- **F1 tokens** mide la generación; el exact match se incluye en el JSON pero suele
  ser 0 porque el modelo parafrasea.
- **Alucinación** es la proporción de afirmaciones que el juez no encuentra
  respaldadas por el contexto. Solo aparece si el barrido activó el juez.
- **Latencia** incluye embedding, recuperación y generación. **Coste** usa los
  precios declarados en la configuración; los modelos locales cuestan 0.
