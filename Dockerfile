FROM node:22-slim AS frontend-builder
WORKDIR /src/frontend
RUN corepack enable
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock /app/backend/
RUN uv sync --directory /app/backend --frozen --no-dev
COPY backend/app /app/backend/app
COPY policies /app/policies
COPY assets/simulated_helmet /app/assets/simulated_helmet
COPY eval/results/summary.json /app/eval/results/summary.json
COPY --from=frontend-builder /src/frontend/dist /app/frontend/dist

ENV REFLEXOPS_DB_PATH=/tmp/reflexops_data/reflexops.db \
    REFLEXOPS_EVIDENCE_DIR=/tmp/reflexops_data/evidence_blobs \
    REFLEXOPS_KEY_DIR=/tmp/reflexops_data/keys

EXPOSE 8080
CMD ["sh", "-c", "exec uv run --directory /app/backend --offline --no-sync uvicorn app.main:get_default_app --factory --host 0.0.0.0 --port ${PORT:-8080}"]
