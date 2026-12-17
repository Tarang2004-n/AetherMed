# Stage 1: Build static Next.js clinical cockpit
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ .
ENV NEXT_PUBLIC_API_URL=""
RUN npm run build

# Stage 2: Unified FastAPI + ML runtime serving API and static UI
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so downstream packages reuse it instead of CUDA builds
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0

COPY requirements.deploy.txt .
RUN pip install -r requirements.deploy.txt

# Pre-cache embedding model into the image for fast startup and offline reliability
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
ENV HF_HUB_OFFLINE=1

COPY backend ./backend
COPY src ./src
COPY data ./data
COPY models ./models
COPY --from=frontend-builder /frontend/out ./frontend/out

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
