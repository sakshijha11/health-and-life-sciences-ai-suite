# syntax=docker/dockerfile:1
# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Microscopy Planner Agent: FastAPI + built React UI (CPU inference; LLM via OVMS).

FROM node:20-bookworm-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
RUN npm run build && rm -rf dist/demo

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src MICRO_VAR_DIR=/data
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 micro
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src/ src/
COPY skills/ skills/
COPY models.yaml .
COPY --from=ui /ui/dist ui/dist
RUN mkdir -p /data /models && chown micro:micro /data
USER micro
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8090/api/health')"
CMD ["python", "-m", "microscopy_agent.server", "--host", "0.0.0.0", "--port", "8090"]
