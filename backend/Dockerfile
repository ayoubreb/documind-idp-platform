# Contexte de build = racine du dépôt (pour inclure ai_pipeline/)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 appuser \
    && mkdir -p /app /data/uploads /data/models_registry

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r backend/requirements.txt

COPY --chown=appuser:appuser backend ./backend
COPY --chown=appuser:appuser ai_pipeline ./ai_pipeline
RUN chown -R appuser:appuser /app /data

WORKDIR /app/backend
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
