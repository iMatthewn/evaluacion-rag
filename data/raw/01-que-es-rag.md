# ¿Qué es RAG?

La generación aumentada por recuperación (RAG, por *Retrieval-Augmented Generation*) es un
patrón de arquitectura que combina un motor de búsqueda con un modelo de lenguaje. En
lugar de pedirle al modelo que responda solo con lo que aprendió durante su entrenamiento,
el sistema primero busca fragmentos relevantes en una colección de documentos y luego le
entrega esos fragmentos al modelo como contexto.

## El problema que resuelve

Un modelo de lenguaje tiene tres limitaciones prácticas: su conocimiento se congela en la
fecha de entrenamiento, no conoce documentos privados de una organización y puede inventar
datos cuando no sabe algo. RAG ataca las tres: los documentos se actualizan sin reentrenar
el modelo, el conocimiento privado entra por el contexto y la respuesta puede citar la
fuente exacta que la respalda.

## Componentes

1. **Ingesta**: se leen los documentos en bruto (PDF, Markdown, HTML, texto).
2. **Fragmentación**: cada documento se divide en trozos o *chunks* de tamaño manejable.
3. **Embeddings**: un modelo convierte cada fragmento en un vector numérico.
4. **Base vectorial**: los vectores se guardan en un índice que permite búsquedas por
   similitud.
5. **Recuperación**: la pregunta también se convierte en vector y se buscan los fragmentos
   más cercanos.
6. **Generación**: el modelo recibe la pregunta y los fragmentos recuperados, y responde
   citando las fuentes.

## Ventajas y límites

RAG reduce las alucinaciones y hace auditable la respuesta, porque cada afirmación puede
rastrearse hasta un documento. También permite actualizar el conocimiento sin reentrenar.
Sus límites son igual de importantes: si la recuperación falla, el modelo no puede
responder bien; si los fragmentos están mal cortados, se pierde contexto; y si el corpus
contiene instrucciones maliciosas, el sistema es vulnerable a inyección de prompt. Por eso
un RAG serio se evalúa en dos dimensiones: calidad de la recuperación y calidad de la
generación.
