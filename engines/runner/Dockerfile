# Build from the repository root:
# docker build -f engines/runner/Dockerfile -t va-runner .
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY label_spaces ./label_spaces
COPY cause_maps ./cause_maps
RUN uv sync --frozen --extra classifiers --extra deploy --no-dev \
    && useradd --create-home --uid 10001 runner
ENV PATH="/app/.venv/bin:$PATH"
USER runner
ENTRYPOINT ["va", "workflow"]
CMD ["--help"]
