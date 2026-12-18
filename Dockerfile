FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /uvx /bin/
WORKDIR /app
ENV UV_LINK_MODE=copy
COPY . /app
RUN uv sync --locked --no-dev --extra api --extra ui --extra analytics --extra tracing
RUN useradd --create-home --uid 1000 fabx && mkdir -p /app/data && chown fabx:fabx /app/data
USER fabx
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
CMD ["/app/.venv/bin/uvicorn", "fabx.api.main:app_from_env", "--factory", "--host", "0.0.0.0"]
