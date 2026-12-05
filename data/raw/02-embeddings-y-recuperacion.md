# Embeddings y recuperación

Un embedding es una representación vectorial de un texto. El modelo de embeddings
convierte una frase, un párrafo o un documento en una lista de números de dimensión fija,
de modo que textos con significado parecido quedan cerca en el espacio vectorial. La
distancia más usada es la similitud coseno, que mide el ángulo entre dos vectores e ignora
su magnitud.

## Fragmentación y solapamiento

Antes de calcular embeddings, el documento se divide en fragmentos. Un fragmento demasiado
grande diluye la señal y mete ruido en el contexto; uno demasiado pequeño pierde la idea
completa. El solapamiento entre fragmentos consecutivos evita cortar una idea justo en la
frontera: si una respuesta empieza al final de un trozo y termina al principio del
siguiente, el solapamiento garantiza que al menos uno de los dos contenga la idea completa.

## Búsqueda

La búsqueda vectorial devuelve los `k` fragmentos más similares a la pregunta. Ese
parámetro se llama `top_k` y es una decisión de ingeniería: un `k` pequeño da contexto
preciso pero puede omitir la respuesta; un `k` grande aumenta la probabilidad de incluirla
pero también el ruido, la latencia y el coste en tokens.

Para mejorar la calidad se suelen combinar varias técnicas:

- **Búsqueda híbrida**: suma búsqueda vectorial y búsqueda por palabras clave (BM25), útil
  para nombres propios, códigos y siglas.
- **Reranking**: un modelo más pequeño reordena los candidatos recuperados antes de
  pasarlos al modelo generador.
- **Filtros por metadatos**: restringir por fecha, autor, idioma o sección del documento.

La recuperación es la etapa que más impacta la calidad final. Si el fragmento correcto no
está entre los recuperados, el mejor modelo del mundo no podrá responder con fundamento.
