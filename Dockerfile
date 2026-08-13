FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INVENTORY_DATA_DIR=/data

WORKDIR /app

COPY pyproject.toml requirements.lock README.md ./
COPY src ./src
COPY scripts ./scripts
COPY data ./data
COPY app.py ./

RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir . -c requirements.lock \
 && useradd --create-home --uid 10001 appuser \
 && mkdir -p /data \
 && chown -R appuser:appuser /data /app

USER appuser

EXPOSE 8501
VOLUME ["/data"]

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
