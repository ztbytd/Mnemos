FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MEM0_TELEMETRY=false \
    HOME=/home/mem0

WORKDIR /app

COPY evaluation/baselines/mem0_service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY evaluation/baselines/mem0_service/app.py ./app.py

RUN groupadd -r mem0 && \
    useradd -r -m -d /home/mem0 -g mem0 mem0 && \
    mkdir -p /data/qdrant && \
    chown -R mem0:mem0 /app /data /home/mem0

USER mem0

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=12 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
