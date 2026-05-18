FROM nvidia/cuda:12.9.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip \
    git curl wget \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --break-system-packages --no-cache-dir uv

WORKDIR /app

# Install dependencies via uv with --system flag
COPY requirements.txt /app/requirements.txt
RUN uv pip install --system --break-system-packages -r requirements.txt --no-cache-dir

# Copy scripts (benchmark code)
COPY scripts/ /app/scripts/

# Set environment
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV HF_HUB_ENABLE_HF_TRANSFER=0

CMD ["python3", "/app/scripts/benchmark.py"]
