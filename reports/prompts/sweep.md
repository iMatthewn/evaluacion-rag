# Informe de evaluación RAG

- **Generado:** 2026-12-05T00:07:02+00:00
- **Dataset:** `data\eval\golden.jsonl`
- **Documentos:** `data\raw`
- **Ejecuciones:** 3

## Comparación

| Ejecución | Recall@k | MRR | F1 tokens | Alucinación | p50 | p95 | Tokens | Coste |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c900-o150__ollama-llama3-1-8b__k4__conciso__r1` | 100.0 % | 85.0 % | 50.5 % | — | 7.14 s | 8.70 s | 10588 | local |
| `c900-o150__ollama-llama3-1-8b__k4__estricto__r1` | 100.0 % | 85.0 % | 36.4 % | — | 7.98 s | 16.06 s | 11015 | local |
| `c900-o150__ollama-llama3-1-8b__k4__abierto__r1` | 100.0 % | 85.0 % | 30.6 % | — | 8.60 s | 17.72 s | 10992 | local |

## Mejor configuración

`c900-o150__ollama-llama3-1-8b__k4__conciso__r1` con F1 de tokens 50.5 %, recall@k 100.0 % y latencia p95 8.70 s.

### Casos de la mejor ejecución

| Caso | F1 | Citas válidas | Latencia | Respuesta |
| --- | --- | --- | --- | --- |
| `rag-001` | 45.3 % | 100.0 % | 8.62 s | La generación aumentada por recuperación (RAG) es un patrón de arquitectura que combina un motor de búsqueda con un mode… |
| `rag-002` | 64.0 % | 100.0 % | 6.95 s | Un sistema RAG tiene los siguientes componentes: ingesta, fragmentación, embeddings, base vectorial, recuperación y gene… |
| `rag-003` | 35.3 % | 100.0 % | 7.33 s | Un embedding es una representación vectorial de un texto, que convierte una frase, párrafo o documento en una lista de n… |
| `rag-004` | 50.0 % | 100.0 % | 5.47 s | El solapamiento entre fragmentos evita cortar una idea justo en la frontera, garantizando que al menos uno de los dos co… |
| `rag-005` | 56.1 % | 100.0 % | 8.77 s | La métrica Recall@k mide la proporción de preguntas en las que la fuente correcta aparece entre los k fragmentos recuper… |
| `rag-006` | 50.0 % | 100.0 % | 7.50 s | El MRR (Mean Reciprocal Rank) mide el promedio del inverso de la posición de la primera fuente relevante [1]. Es decir, … |
| `rag-007` | 28.6 % | 100.0 % | 7.93 s | Una alucinación en RAG se detecta comprobando cada afirmación contra los fragmentos recuperados, con un evaluador humano… |
| `rag-008` | 64.5 % | 100.0 % | 5.60 s | Los vectores de modelos distintos no son comparables entre sí, por lo que se debe reconstruir el índice completo [1]. |
| `rag-009` | 31.1 % | 100.0 % | 4.56 s | Un ataque de inyección de prompt en un RAG ocurre cuando el corpus contiene instrucciones maliciosas que se utilizan par… |
| `rag-010` | 80.0 % | 100.0 % | 6.21 s | Un presupuesto habitual es responder en menos de tres segundos en el percentil 95 [1]. |

## Cómo leerlo

- **Recall@k** y **MRR** miden la recuperación: si la fuente correcta entra en el
  contexto y en qué posición.
- **F1 tokens** mide la generación; el exact match se incluye en el JSON pero suele
  ser 0 porque el modelo parafrasea.
- **Alucinación** es la proporción de afirmaciones que el juez no encuentra
  respaldadas por el contexto. Solo aparece si el barrido activó el juez.
- **Latencia** incluye embedding, recuperación y generación. **Coste** usa los
  precios declarados en la configuración; los modelos locales cuestan 0.
