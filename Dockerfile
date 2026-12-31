# MAINTiDOC — Reproducible application image (FastAPI, Streamlit, Telegram Bot)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir poetry

COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root

COPY backend ./backend
COPY frontend ./frontend
COPY bot ./bot
COPY docs ./docs

EXPOSE 8000 8501

CMD ["uvicorn", "backend.api.document_ask_main:app", "--host", "0.0.0.0", "--port", "8000"]
