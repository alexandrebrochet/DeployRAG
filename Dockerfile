# Image Python Linux
FROM python:3.12.10-slim

# Configuration Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

# Dependances systeme
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Installation de PyTorch CPU
RUN python -m pip install --no-cache-dir \
    torch==2.15.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Installation des dependances Python
COPY requirements.docker.txt .

RUN python -m pip install --no-cache-dir \
    -r requirements.docker.txt \
    && python -m pip check

# Copie du code applicatif
COPY api/ ./api/
COPY src/ ./src/
COPY scripts/ ./scripts/

# Utilisateur non root
RUN groupadd --gid 10001 puls \
    && useradd --uid 10001 --gid 10001 \
        --create-home puls \
    && mkdir -p /app/data \
        /app/vectorstore/faiss \
        /app/.cache/huggingface \
    && chown -R puls:puls /app

USER puls

EXPOSE 8000

# Verification de la disponibilite de l'API
HEALTHCHECK --interval=30s --timeout=10s \
    --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"

# Demarrage de l'API
CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1"]