# syntax=docker/dockerfile:1
# The inference tool's image (design §9): Python with the va package and its CPU-only libraries,
# Node with the built UI, and the model packages. No CUDA, no R. e5's weights are not here: the
# first P6.1.3 run downloads them into /work/cache (D13).
#
# Built by scripts/build_tool_image.sh, which assembles the build folder (repo/, ui/, packages/).
# Layers run from the least to the most often changed (D17), so an update pulls only what changed.

ARG PYTHON_IMAGE=python:3.13-slim-bookworm
ARG NODE_IMAGE=node:22-bookworm-slim

# -- the UI, built once -----------------------------------------------------------------------
FROM ${NODE_IMAGE} AS ui
WORKDIR /ui
ENV NEXT_TELEMETRY_DISABLED=1 VA_TOOL_BUILD=1
COPY ui/package.json ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
RUN npm run build

# -- the Python libraries, from the lock file -------------------------------------------------
FROM ${PYTHON_IMAGE} AS python-deps
ENV PIP_NO_CACHE_DIR=1 UV_LINK_MODE=copy
RUN pip install uv==0.12.14
COPY repo/pyproject.toml repo/uv.lock repo/README.md /tmp/lock/
# Every locked library except PyTorch and its CUDA libraries, then PyTorch's CPU-only build of
# the same release. --no-deps: the exported list is already complete.
RUN cd /tmp/lock \
 && uv export --frozen --no-dev --no-hashes --no-emit-project \
      --extra classifiers --extra deploy --extra embed --extra narrative \
    | grep -v -E '^(torch|triton|nvidia-|cuda-)' > /tmp/requirements.txt \
 && uv venv /app/venv --python "$(command -v python3)" \
 && uv pip install --python /app/venv/bin/python --no-deps -r /tmp/requirements.txt \
 && TORCH="$(grep -A1 '^name = "torch"' uv.lock | sed -n 's/^version = "\(.*\)"/\1/p')" \
 && uv pip install --python /app/venv/bin/python --no-deps \
      --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH}"

# -- the tool -----------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS tool
COPY --from=python-deps /app/venv /app/venv
COPY --from=ui /usr/local/bin/node /usr/local/bin/node
RUN useradd --create-home --uid 10001 tool && mkdir -p /work && chown tool:tool /work
WORKDIR /app/ui
COPY --from=ui /ui/.next/standalone ./
COPY --from=ui /ui/.next/static ./.next/static
COPY packages/ /app/packages/
COPY repo/ /app/repo/
ENV VA_REPO_ROOT=/app/repo \
    VA_PYTHON=/app/venv/bin/python \
    VA_WORK_DIR=/work \
    VA_BUILTIN_MODELS=/app/packages \
    VA_MODEL_CACHE=/work/cache \
    VA_TOOL_BUILD=1 \
    NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
USER tool
EXPOSE 3000
VOLUME /work
# The port is published on 127.0.0.1 only (the start scripts); the app refuses other hosts too.
CMD ["node", "server.js"]
