FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ARG APP_REVISION=local

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    PORT=10000 \
    APP_REVISION=$APP_REVISION

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements*.txt backend/
RUN python -m pip install --no-cache-dir -r backend/requirements.txt -r backend/requirements-ml.txt

COPY --chown=10001:10001 backend/ backend/
COPY --chown=10001:10001 data/ data/
COPY --chown=10001:10001 docs/ docs/
COPY --chown=10001:10001 reconstruction/ reconstruction/
COPY --chown=10001:10001 replication/ replication/
COPY --chown=10001:10001 research_source/ research_source/
COPY --chown=10001:10001 scenario_models/ scenario_models/
COPY --chown=10001:10001 tests/test_scenario.py tests/test_scenario.py
COPY --from=frontend /build/dist frontend/dist

USER 10001:10001
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','10000')+'/api/ready',timeout=4)"

CMD ["sh", "-c", "exec python -m uvicorn --app-dir backend app:app --host 0.0.0.0 --port \"$PORT\""]
