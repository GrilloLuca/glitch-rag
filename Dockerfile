FROM python:3.12-slim

# uv from its official image, pinned
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first: this layer stays cached until uv.lock changes
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then the code, which changes often. Readable by all, writable only by root:
# permissions must not depend on those of the files on the builder's machine.
COPY app/ app/
COPY config/ config/
RUN chmod -R a+rX,go-w app config

# Do not run as root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["fastapi", "run", "app/main.py", "--port", "8000"]
