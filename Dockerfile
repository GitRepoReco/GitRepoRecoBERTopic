FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

ARG APP_VERSION=dev
ENV APP_VERSION=${APP_VERSION}

WORKDIR /app

# libgomp1 : OpenMP (numpy / scikit-learn / hdbscan)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# BERTopic SANS ses dépendances : il tirerait torch et sentence-transformers (~6 Go) alors que les embeddings viennent de la base.
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps bertopic==0.17.4

RUN useradd --create-home --uid 10001 app && mkdir -p /tmp/numba_cache && chown app /tmp/numba_cache
COPY app ./app
USER app

EXPOSE 8000

# UN SEUL processus uvicorn (jamais --workers) : le gestionnaire de jobs vit dans ce processus et n'admet qu'une instance.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python app/healthcheck.py || exit 1
