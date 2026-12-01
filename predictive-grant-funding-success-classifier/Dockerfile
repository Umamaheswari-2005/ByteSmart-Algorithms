# Use slim Python Linux image for minimal docker footprint
FROM python:3.11-slim

# Install uv from its official image, then let uv manage the locked environment.
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /bin/

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=9103 \
    HOST=0.0.0.0 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install system dependencies if required
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies from the locked project manifest first for Docker layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Layer 2: Copy application code and trained model binaries
COPY app/ ./app/
COPY model/ ./model/

# Expose target network port
EXPOSE 9103

# Healthcheck definition inside container
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:9103/health || exit 1

# ASGI server command binding to 0.0.0.0:9103
CMD ["uv", "run", "--no-sync", "uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "9103", "--workers", "2"]
