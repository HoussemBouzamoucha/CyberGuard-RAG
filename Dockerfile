# CyberGuard RAG as an HTTP service (api.py).
#   docker build -t cyberguard-rag .
#   docker run -p 8000:8000 -e GROQ_API_KEY=gsk_... cyberguard-rag
# GROQ_API_KEY is only needed for POST /answer; /retrieve works without it.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

COPY src/ src/
COPY scripts/build_index.py scripts/
COPY data/processed/chunks/ data/processed/chunks/
COPY api.py .

# Download the embedding model and build the default index into the image.
RUN python scripts/build_index.py semantic_adjusted_v2

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
