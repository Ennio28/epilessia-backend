FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/srv/backend/.venv/bin:$PATH"

# /srv/frontend/dist (montato a parte) e' dove l'app cerca la UI: ROOT.parent / "frontend" / "dist"
WORKDIR /srv/backend

# Dipendenze prima del codice, cosi' il layer resta in cache
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

COPY app ./app

RUN useradd --system --create-home epilessia \
    && mkdir -p data saved_models state \
    && chown -R epilessia data saved_models state
USER epilessia

ENV EPILESSIA_DB=/srv/backend/state/epilessia.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
