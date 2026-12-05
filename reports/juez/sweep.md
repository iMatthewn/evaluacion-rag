# Informe de evaluación RAG

- **Generado:** 2026-12-05T00:09:57+00:00
- **Dataset:** `data\eval\golden.jsonl`
- **Documentos:** `data\raw`
- **Ejecuciones:** 1

## Comparación

| Ejecución | Recall@k | MRR | F1 tokens | Alucinación | p50 | p95 | Tokens | Coste |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c900-o150__ollama-llama3-1-8b__k4__estricto__r1` | 100.0 % | 85.0 % | 36.2 % | 20.0 % | 16.64 s | 20.76 s | 11047 | local |

## Mejor configuración

`c900-o150__ollama-llama3-1-8b__k4__estricto__r1` con F1 de tokens 36.2 %, recall@k 100.0 % y latencia p95 20.76 s.

### Casos de la mejor ejecución

| Caso | F1 | Citas válidas | Latencia | Respuesta |
| --- | --- | --- | --- | --- |
| `rag-001` | 41.5 % | 100.0 % | 19.31 s | RAG (Retrieval-Augmented Generation) es un patrón de arquitectura que combina un motor de búsqueda con un modelo de leng… |
| `rag-002` | 39.0 % | 100.0 % | 17.16 s | Un sistema RAG tiene los siguientes componentes [1]: ingesta, fragmentación, embeddings, base vectorial, recuperación y … |
| `rag-003` | 25.3 % | 100.0 % | 20.32 s | Un embedding es una representación vectorial de un texto, que convierte una frase, un párrafo o un documento en una list… |
| `rag-004` | 28.1 % | 100.0 % | 15.51 s | El solapamiento entre fragmentos evita cortar una idea justo en la frontera, garantizando que al menos uno de los dos co… |
| `rag-005` | 56.1 % | 100.0 % | 15.97 s | La métrica Recall@k mide la proporción de preguntas en las que la fuente correcta aparece entre los `k` fragmentos recup… |
| `rag-006` | 46.2 % | 100.0 % | 16.12 s | El MRR (Mean Reciprocal Rank) mide el promedio del inverso de la posición de la primera fuente relevante [1]. Si la fuen… |
| `rag-007` | 28.6 % | 100.0 % | 21.12 s | Una alucinación en RAG se detecta comprobando cada afirmación contra los fragmentos recuperados, con un evaluador humano… |
| `rag-008` | 37.3 % | 100.0 % | 14.74 s | El cambio de modelo de embeddings obliga a reconstruir el índice completo porque los vectores de modelos distintos no so… |
| `rag-009` | 9.7 % | 100.0 % | 18.60 s | Un ataque de inyección de prompt en un RAG ocurre cuando el sistema se vulnera a instrucciones maliciosas en el corpus, … |
| `rag-010` | 50.0 % | 100.0 % | 13.53 s | El presupuesto de latencia habitual en el percentil 95 es responder en menos de tres segundos [1]. La generación domina … |

## Cómo leerlo

- **Recall@k** y **MRR** miden la recuperación: si la fuente correcta entra en el
  contexto y en qué posición.
- **F1 tokens** mide la generación; el exact match se incluye en el JSON pero suele
  ser 0 porque el modelo parafrasea.
- **Alucinación** es la proporción de afirmaciones que el juez no encuentra
  respaldadas por el contexto. Solo aparece si el barrido activó el juez.
- **Latencia** incluye embedding, recuperación y generación. **Coste** usa los
  precios declarados en la configuración; los modelos locales cuestan 0.
