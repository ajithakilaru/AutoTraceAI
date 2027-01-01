# CPU image of AutoTrace AI: dashboard by default, any `autotrace-ai` command otherwise.
#   docker build -t autotrace-ai .
#   docker run --rm --network none autotrace-ai quick-demo
# Simulation-only research software. Do not expose the dashboard: it has no login.

FROM python:3.11-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The dependencies and the project are separate, so that a source change replaces a small layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv build --wheel --out-dir /dist \
    && uv pip install --no-deps --compile-bytecode --target /app/project /dist/*.whl

FROM python:3.11-slim-trixie
WORKDIR /app
RUN useradd --create-home --uid 10001 autotrace \
    && mkdir data \
    && chown autotrace:autotrace data
COPY --from=build /app/.venv ./.venv
COPY --from=build /app/project ./project
COPY .streamlit ./.streamlit
COPY configs ./configs
COPY datasets/sample ./datasets/sample
COPY regression ./regression
COPY benchmarks ./benchmarks
ENV PATH=/app/project/bin:/app/.venv/bin:$PATH \
    PYTHONPATH=/app/project \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib
USER autotrace
VOLUME /app/data
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
ENTRYPOINT ["autotrace-ai"]
# 0.0.0.0 is the container's own network. Publish the port on 127.0.0.1 only.
CMD ["dashboard", "--address", "0.0.0.0", "--no-browser"]
