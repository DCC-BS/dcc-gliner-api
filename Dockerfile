# Stage 1: Build
FROM ubuntu:26.04 AS build

# curl and jq are for models-sbom (below)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl jq && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.31 /uv /uvx /bin/
# Lists the baked-in model as a CycloneDX file, from the shared mise base image
COPY --from=ghcr.io/dcc-bs/dcc-docker-images/mise:13-slim /usr/local/bin/models-sbom /usr/local/bin/models-sbom

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python

WORKDIR /app

# Dependency caching layer: only invalidated when the lockfile changes
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# Pre-download the GLiNER2 model into the image so the first request needs no
# network. Placed before `COPY . /app` and bind-mounting only the script, so
# this heavy layer is cached independently of application source changes
# (re-runs only when the script or the deps change). Set PRELOAD_MODEL=false to
# skip the download.
#
# The model is pinned to a commit, so the image holds exactly the files the SBOM
# names. When you change GLINER_MODEL, change GLINER_MODEL_REVISION with it (the
# full 40-character commit hash from the model's Hugging Face page).
ARG GLINER_MODEL=fastino/gliner2-multi-v1
ARG GLINER_MODEL_REVISION=ce747d79a8e362d3dee0b0b26d1201f7f1a8615a
ARG PRELOAD_MODEL=true
RUN --mount=type=bind,source=tools/download_model.py,target=/tmp/download_model.py \
    mkdir -p /opt/models && \
    if [ "${PRELOAD_MODEL}" = "true" ]; then \
      HF_HOME=/opt/models GLINER_MODEL="${GLINER_MODEL}" GLINER_MODEL_REVISION="${GLINER_MODEL_REVISION}" \
        /app/.venv/bin/python /tmp/download_model.py; \
    fi

# List the baked-in model in the image SBOM: a CycloneDX file with the model's
# commit and the SHA-256 of its files, which BuildKit's SBOM scan (syft) reads
# from inside the image. It lives in /app, outside the hf-cache volume mount.
RUN if [ "${PRELOAD_MODEL}" = "true" ]; then \
      models-sbom /app/models.cdx.json \
        "${GLINER_MODEL}@${GLINER_MODEL_REVISION}=/opt/models/hub/models--$(echo "${GLINER_MODEL}" | sed 's|/|--|g')/snapshots/${GLINER_MODEL_REVISION}"; \
    fi

COPY . /app

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Stage 2: Runtime
FROM ubuntu:26.04

ENV TZ=Europe/Zurich

# No CUDA in the base image: torch loads the CUDA libraries from the nvidia-*
# wheels in the venv. The NVIDIA container toolkit injects the driver at
# runtime and needs these two to know what to mount.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# TLS roots for HTTPS downloads (model fetch from HuggingFace); the plain
# ubuntu image ships none.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Replace the default ubuntu user (member of sudo group) with a locked-down app user
RUN userdel -r ubuntu && \
    groupadd --gid 1000 app && \
    useradd --uid 1000 --gid app --create-home --shell /usr/sbin/nologin app

# uv-managed Python interpreter; the venv's python symlinks resolve here
COPY --from=build /opt/uv/python /opt/uv/python
COPY --from=build --chown=app:app /app /app

# Baked model cache. Copied to the runtime HF cache location so the model is
# found with no env var. When compose mounts the (empty) hf-cache named volume
# over this path, Docker seeds the volume from these contents on first start.
COPY --from=build --chown=app:app /opt/models /app/.cache/huggingface

ENV PATH="/app/.venv/bin:$PATH"

# Point the HuggingFace cache at the baked model location so no network is needed
ENV HF_HOME=/app/.cache/huggingface

# No PYTORCH_CUDA_ALLOC_CONF=expandable_segments here: it allocates through the
# CUDA virtual memory API, which shared GPU slices (the UAT H100) do not
# support, and the model then fails to load. Set it per deployment where the
# card supports it; the scan plan alone keeps within the budget without it.

# Ray Serve's HTTP proxy must listen on all interfaces for Docker port mapping
ENV RAY_SERVE_DEFAULT_HTTP_HOST=0.0.0.0

USER app

EXPOSE 8000

CMD ["ray", "serve", "run", "dcc_gliner_api.app:app"]
