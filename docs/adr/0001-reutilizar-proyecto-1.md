# ADR 0001 — Reutilizar el Proyecto 1 como librería

## Contexto

El Proyecto 1 (`asistente-rag`) ya implementa ingesta, fragmentación, Chroma,
recuperación, prompts, proveedores compatibles con OpenAI y métricas base. El
Proyecto 2 necesita comparar configuraciones de ese mismo sistema, no construir
otro RAG.

## Decisión

Depender de `asistente-rag` como paquete instalado desde su repositorio Git, fijado
a un commit concreto en `pyproject.toml`, y añadir una capa de barrido, citas, juez
y publicación de informes.

## Alternativas

1. **Copiar el código del Proyecto 1.** Duplica mantenimiento y las métricas
   acabarían divergiendo.
2. **Monorepo con ambos proyectos.** Complica la publicación incremental y los
   repos ya están separados por diseño.
3. **Usar un framework de evaluación externo (Ragas, DeepEval).** Añade una caja
   negra difícil de auditar y dependencias pesadas para un corpus pequeño.

## Consecuencias

- El banco hereda cualquier cambio del Proyecto 1 al actualizar el commit fijado.
- Los tests del Proyecto 2 necesitan instalar el paquete desde Git; la CI lo hace
  con `uv sync --frozen`.
- El Proyecto 1 debe exponer sus módulos públicos y `py.typed` para que `mypy`
  estricto funcione. Se añadió `py.typed` en el commit `272f31c`.
- La instalación requiere `git` en la imagen Docker.
