FROM python:3.12-slim

# git es necesario para instalar el Proyecto 1 como dependencia.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY app_streamlit.py README.md ./

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL="http://host.docker.internal:11434/v1"

ENTRYPOINT ["evaluacion-rag"]
CMD ["--help"]
