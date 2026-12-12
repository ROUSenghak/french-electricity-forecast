FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY .streamlit ./.streamlit
COPY configs/regional_release_v2.yaml configs/calendar.yaml ./configs/
COPY data/sample ./data/sample
COPY docs/chronos2_evidence.json ./docs/
RUN uv sync --locked --no-dev --extra platform --no-editable
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
RUN useradd --create-home powercast && mkdir -p /app/runtime && chown powercast /app/runtime
USER powercast
EXPOSE 8000 8501
CMD ["uvicorn", "powercast.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
