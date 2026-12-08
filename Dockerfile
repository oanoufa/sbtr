# syntax=docker/dockerfile:1

# Pin base images so upstream tag updates don't invalidate dependency layers.
FROM ghcr.io/astral-sh/uv@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv
# Build MAFFT from source
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS mafft-builder

ENV MAFFT_VERSION=7.526
ARG MAFFT_SHA256=2d81ba74ad6181df3c662b882f529734f3eb78af9b205d6840ca345612bf6410

RUN apt-get update \
    && apt-get install -y --no-install-recommends wget gcc make libc6-dev \
    && cd /tmp \
    && wget -O mafft-src.tgz https://gitlab.com/sysimm/mafft/-/archive/v${MAFFT_VERSION}/mafft-v${MAFFT_VERSION}.tar.gz \
    && echo "${MAFFT_SHA256}  mafft-src.tgz" | sha256sum -c - \
    && tar -xzf mafft-src.tgz \
    && cd mafft-v${MAFFT_VERSION}/core \
    && make PREFIX=/opt/mafft \
    && make PREFIX=/opt/mafft install \
    && rm -rf /tmp/* \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Runtime Image
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS runtime
LABEL maintainer="olivier.anoufa@pasteur.fr"

# Installed awk and grep/sed to support MAFFT scripts in slim environments
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 gawk \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy MAFFT binaries and binary dependencies from builder
COPY --from=mafft-builder /opt/mafft /opt/mafft
ENV PATH="/opt/mafft/bin:$PATH"

WORKDIR /app

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# 1. Dependencies only
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache

# 2. Project
COPY README.md ./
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