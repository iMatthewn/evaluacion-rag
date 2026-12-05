# ADR 0002 — Métricas deterministas y juez local

## Contexto

Un RAG puede fallar en la recuperación, en la generación o en las citas. Medir solo
la respuesta final mezcla las tres causas. Además, el proyecto debe funcionar sin
claves de API y sin enviar documentos a terceros.

## Decisión

1. Medir **recuperación** con `recall@k`, `MRR` y `tasa_fuente_correcta`, usando la
   fuente esperada del golden set.
2. Medir **generación** con exact match y F1 de tokens.
3. Medir **citas** con validez (la cita existe) y cobertura (cada frase tiene cita).
4. Medir **fidelidad** con un juez local que recibe solo pregunta, contexto y
   respuesta, y devuelve afirmaciones tipadas en JSON.
5. Guardar todas las respuestas y veredictos en el JSON para auditoría posterior.

## Alternativas

- **Solo LLM-as-judge.** Caro, lento y opaco; no separa recuperación de generación.
- **Solo métricas léxicas.** Rápidas, pero no detectan afirmaciones inventadas que
  comparten vocabulario con el contexto.
- **Ragas/DeepEval.** Más métricas estándar, pero añaden dependencias y llamadas
  ocultas que dificultan explicar cada número.

## Consecuencias

- El juez es un modelo local (`llama3.1:8b` en el informe publicado). Cuando juzga
  respuestas de sí mismo puede tener sesgo de autocomplacencia; se documenta.
- El F1 de tokens penaliza respuestas correctas pero largas. Se publica junto a
  recall, citas y alucinación, nunca como único criterio.
- Un JSON inválido del juez no se convierte en 0 % de alucinación: se registra el
  error y el caso se excluye del agregado.
- El golden set de 10 casos permite comparar configuraciones entre sí; no permite
  afirmar calidad absoluta.
