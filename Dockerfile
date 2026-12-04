# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:latest AS uv
# Build MAFFT from source
FROM python:3.11-slim AS mafft-builder

ENV MAFFT_VERSION=7.526

RUN apt-get update \
    && apt-get install -y --no-install-recommends wget gcc make libc6-dev \
    && cd /tmp \
    && wget -O mafft-src.tgz https://gitlab.com/sysimm/mafft/-/archive/v${MAFFT_VERSION}/mafft-v${MAFFT_VERSION}.tar.gz \
    && tar -xzf mafft-src.tgz \
    && cd mafft-v${MAFFT_VERSION}/core \
    && make \
    && make install \
    && rm -rf /tmp/* \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Resolve and fetch the latest tag of sbtr
FROM python:3.11-slim AS sbtr-src
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ARG CACHEBUST=0
RUN set -eux; \
    : "cache buster: ${CACHEBUST}"; \
    SBTR_TAG="$(git ls-remote --tags --refs --sort=-v:refname \
        https://github.com/oanoufa/sbtr 'v*' | head -n1 | sed 's|.*refs/tags/||')"; \
    test -n "${SBTR_TAG}"; \
    echo "Installing sbtr ${SBTR_TAG}"; \
    mkdir /src; \
    curl -fsSL -o /tmp/sbtr.tar.gz "https://github.com/oanoufa/sbtr/archive/refs/tags/${SBTR_TAG}.tar.gz"; \
    tar -xzf /tmp/sbtr.tar.gz -C /src --strip-components=1; \
    echo "${SBTR_TAG}" > /src/.sbtr_version

# Runtime Image
FROM python:3.11-slim AS runtime
LABEL maintainer="olivier.anoufa@pasteur.fr"

# Installed awk and grep/sed to support MAFFT scripts in slim environments
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 gawk \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy MAFFT binaries and binary dependencies from builder
COPY --from=mafft-builder /usr/local/bin/ /usr/local/bin/
COPY --from=mafft-builder /usr/local/libexec/mafft/ /usr/local/libexec/mafft/

WORKDIR /app

# Copy the latest tagged source
COPY --from=sbtr-src /src/ /app/

# Install dependencies from the project metadata.
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# 1. Dependencies only: this layer changes only when the lock file changes
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache

# 2. Your code: small layer, changes every release
COPY src/ ./src/
RUN uv sync --locked --no-cache

ENV PATH="/app/.venv/bin:$PATH"

# Setup writable temporary directories in standard /tmp
ENV TMPDIR=/tmp \
    TEMP=/tmp \
    TMP=/tmp \
    MAFFT_TMPDIR=/tmp/mafft \
    MPLCONFIGDIR=/tmp/mpl_config \
    HF_HOME=/tmp/huggingface \
    TRANSFORMERS_CACHE=/tmp/huggingface

RUN mkdir -p /tmp/mpl_config /tmp/huggingface /tmp/mafft /tmp/cache \
    && chmod -R 1777 /tmp

ENTRYPOINT ["sbtr"]
CMD ["--help"]