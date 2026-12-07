# syntax=docker/dockerfile:1
FROM python:3.11-bullseye as base

FROM base as pybuilder

RUN set -eux; \
        apt update; \
        apt install -y --no-install-recommends \
        libolm-dev \
        ; \
        rm -rf /var/lib/apt/lists/*

COPY requirements.txt /requirements.txt

# CPU-only PyTorch is the default: much smaller image and faster CI builds.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -U pip setuptools wheel && \
    pip install --user torch torchaudio \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --user -r /requirements.txt && \
    rm /requirements.txt

# GPU build (CUDA 12.1 wheels). To use it, comment out the CPU install above
# and uncomment the block below, then build locally with GPU support.
# RUN --mount=type=cache,target=/root/.cache/pip \
#     pip install -U pip setuptools wheel && \
#     pip install --user torch torchaudio \
#         --index-url https://download.pytorch.org/whl/cu121 && \
#     pip install --user -r /requirements.txt && \
#     rm /requirements.txt

# Force these into /root/.local: the global setuptools/wheel install already
# satisfies `packaging`, otherwise it would be missing in the runner stage.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --user --ignore-installed packaging more_itertools


FROM base as runner
RUN set -eux; \
        apt update; \
        apt install -y --no-install-recommends \
        libolm-dev \
        ; \
        rm -rf /var/lib/apt/lists/*

COPY --from=pybuilder /root/.local /usr/local
COPY . /app


FROM runner
WORKDIR /app
CMD ["python", "src/bot.py"]
