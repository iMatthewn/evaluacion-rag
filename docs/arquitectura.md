# Arquitectura

El banco de evaluación es una capa fina sobre el Proyecto 1 (`asistente-rag`). No
reimplementa ingesta, fragmentación, Chroma ni proveedores: los importa como
librería y añade lo necesario para comparar configuraciones y publicar resultados.

## Flujo

```text
configs/*.yaml
      │
      ▼
SweepConfig.expand() ──► RunConfig × N
      │
      ▼
ensure_index()  ──► caché por (chunking + embeddings)
      │                 └─ manifiesto con hash de los documentos
      ▼
por caso: embedir pregunta → recuperar top_k → generar → citas
      │                                         └─ juez opcional
      ▼
agregar métricas ──► sweep.json (fuente de verdad)
      │
      ├──► sweep.md
      ├──► gráficos PNG
      ├──► index.html estático
      └──► demo Streamlit
```

## Componentes

| Módulo | Responsabilidad |
| --- | --- |
| `config.py` | Valida el YAML y expande el producto cartesiano de índices, modelos, `top_k`, prompts y repeticiones. |
| `indexes.py` | Reutiliza índices entre ejecuciones mediante un manifiesto con el hash de los documentos y el modelo de embeddings. |
| `runner.py` | Ejecuta cada caso de extremo a extremo y agrega recuperación, generación, citas, latencia y coste. |
| `citations.py` | Extrae citas `[n]`, detecta índices fuera de rango y mide cobertura por frase. |
| `judge.py` | Divide la respuesta en afirmaciones y pide a un modelo que marque cuáles respalda el contexto. |
| `report.py` | Genera Markdown, gráficos y una página HTML autocontenida desde el JSON. |
| `cli.py` | Comandos `barrido`, `informe` y `comparar`. |

## Por qué el índice se cachea

Un barrido cambia `top_k`, el modelo de chat o el prompt, pero no los documentos ni
los embeddings. Reindexar en cada combinación multiplicaría el tiempo sin cambiar
los vectores. El manifiesto guarda:

- el hash del contenido de todos los documentos;
- el tamaño de fragmento y el solapamiento;
- el proveedor y modelo de embeddings;
- el número de fragmentos y las fuentes.

Si el hash o el número de fragmentos no coinciden, el índice se reconstruye. Si el
usuario pasa `--forzar-indice`, se reconstruye siempre.

## Modos de fallo

| Fallo | Comportamiento |
| --- | --- |
| Ollama caído o timeout | El caso registra el error y el barrido continúa; la métrica `errores` lo cuenta. |
| Documentos modificados | El manifiesto invalida el índice y lo reconstruye. |
| Índice corrupto | El manifiesto ilegible se ignora y se reindexa. |
| Recuperación vacía | Se devuelve la negativa explícita, sin llamar al modelo de chat. |
| JSON inválido del juez | Se guarda el error del juez; el caso no entra en la tasa de alucinación. |
| Cita fuera de rango | Cuenta como inválida en `validez_citas`. |
| Modelo de chat sin precios | El coste es 0 y se etiqueta como local. |

## Reproducibilidad

- `uv.lock` fija todas las dependencias.
- `pyproject.toml` fija el commit exacto de `asistente-rag`.
- El YAML fija modelos, prompts, `top_k`, chunking y precios.
- `sweep.json` guarda cada respuesta, fuente, métrica y veredicto del juez.
- Markdown, gráficos y HTML se regeneran desde el JSON sin llamar a ningún modelo.

La latencia y el coste dependen de la máquina y del proveedor. Se publican como
medición de esa ejecución, no como constante del proyecto.
