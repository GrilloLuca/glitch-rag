FROM python:3.12-slim

# uv dalla sua immagine ufficiale, a versione fissata
COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Prima solo le dipendenze: questo strato resta in cache finché uv.lock non cambia
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Poi il codice, che cambia spesso. Leggibile da tutti, scrivibile solo da root:
# i permessi non devono dipendere da quelli dei file sul Mac di chi costruisce.
COPY app/ app/
RUN chmod -R a+rX,go-w app

# Non girare come root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["fastapi", "run", "app/main.py", "--port", "8000"]
