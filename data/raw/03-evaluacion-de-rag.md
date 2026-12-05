# Evaluación de un sistema RAG

Evaluar RAG exige separar dos preguntas: ¿recuperé los documentos correctos? y ¿generé una
respuesta correcta y fiel a esos documentos? Un sistema puede fallar en cualquiera de las
dos etapas, y confundirlas lleva a optimizar la parte equivocada.

## Métricas de recuperación

- **Recall@k**: proporción de preguntas en las que la fuente correcta aparece entre los `k`
  fragmentos recuperados. Es la métrica más importante al principio, porque mide si el
  sistema tiene acceso a la información necesaria.
- **MRR** (*Mean Reciprocal Rank*): promedio del inverso de la posición de la primera
  fuente relevante. Si la fuente correcta aparece primera, aporta 1; si aparece tercera,
  aporta 1/3. Premia ordenar bien, no solo encontrar.

## Métricas de generación

- **Exact match**: coincidencia exacta con la respuesta de referencia, tras normalizar
  mayúsculas y puntuación. Es estricta y poco útil para respuestas largas.
- **F1 por tokens**: solapamiento de palabras entre la respuesta y la referencia. Más
  tolerante que el exact match.
- **Fidelidad** (*faithfulness*): proporción de afirmaciones de la respuesta que están
  respaldadas por el contexto recuperado. Es la métrica clave contra alucinaciones.
- **Tasa de fuente correcta**: proporción de respuestas cuyo contexto contiene la fuente
  esperada. Detecta fallos de recuperación que la generación puede estar disimulando.

## Cómo detectar alucinaciones

La forma más robusta es comprobar cada afirmación contra los fragmentos recuperados, con
un evaluador humano o con un modelo juez que reciba únicamente el contexto. Si una
afirmación no tiene soporte, se marca como alucinación. También conviene medir cuántas
veces el sistema responde "no lo sé" cuando la respuesta no está en el corpus: un sistema
que inventa en ese caso es peor que uno que admite el límite.

## El golden set

Un golden set es un conjunto de preguntas con su respuesta de referencia y la fuente
esperada. Debe cubrir preguntas fáciles, preguntas que cruzan dos documentos y preguntas
cuya respuesta no está en el corpus. Sin casos negativos no se puede medir la tasa de
alucinación. Con 30 a 100 casos bien elegidos se toman decisiones de configuración mucho
mejor que con impresiones subjetivas.
