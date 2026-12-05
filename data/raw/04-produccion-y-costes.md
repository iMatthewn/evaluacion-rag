# Producción, latencia y costes

Un RAG de demo y un RAG de producción se diferencian en cuatro cosas: latencia, coste,
seguridad y mantenimiento del índice.

## Latencia

La latencia total se descompone en tres tramos: embedding de la pregunta, búsqueda
vectorial y generación. La búsqueda suele ser de milisegundos; la generación domina el
tiempo. Para reducirla se puede transmitir la respuesta por streaming, cachear preguntas
frecuentes y limitar el número de fragmentos enviados al modelo. Un presupuesto habitual
es responder en menos de tres segundos en el percentil 95.

## Coste

El coste tiene dos componentes. El índice se paga una vez por documento: embeddings de
todos los fragmentos más almacenamiento. La consulta se paga en cada pregunta: embedding
de la pregunta más tokens de entrada y salida del modelo. Enviar diez fragmentos en lugar
de cuatro multiplica los tokens de entrada. Por eso `top_k` y el tamaño de fragmento son
decisiones económicas, no solo de calidad.

## Seguridad

Los documentos son datos no confiables. Un PDF puede contener instrucciones diseñadas para
manipular al modelo, un ataque de inyección de prompt. Las defensas básicas son delimitar
el contexto, instruir al modelo para que ignore órdenes dentro de los documentos, validar
la salida y no darle herramientas con efectos secundarios sin confirmación humana. Las
citas ayudan a auditar de dónde salió cada afirmación.

## Mantenimiento

El índice se desactualiza. Hay que definir cuándo se reindexa (por cambio de archivo o por
lote nocturno), cómo se eliminan documentos borrados y cómo se versiona el modelo de
embeddings. Cambiar de modelo de embeddings obliga a reconstruir el índice completo, porque
los vectores de modelos distintos no son comparables entre sí. Un panel de monitoreo sano
incluye latencia p50 y p95, coste por consulta, tasa de "no lo sé", feedback del usuario y
porcentaje de respuestas con citas válidas.
