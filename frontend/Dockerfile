FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd -m -u 1000 appuser && mkdir -p /app

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.txt

COPY --chown=appuser:appuser .streamlit ./.streamlit
COPY --chown=appuser:appuser pages ./pages
COPY --chown=appuser:appuser app.py api_client.py ui.py ./
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
