# LifeMate offline runtime image. Model weights are copied from the build
# context; the running container never downloads or calls an external API.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/app

WORKDIR /app
COPY requirements.lock /app/requirements.lock
# Dependencies are installed at image-build time. Runtime is tested with
# `--network none`; use a local wheel cache for a fully air-gapped build.
RUN pip install --no-cache-dir -r /app/requirements.lock

COPY src /app/src
COPY evaluation /app/evaluation
COPY scripts /app/scripts
COPY models /app/models
COPY train+public_test/public_test/zaic_tools /app/zaic_tools
COPY docker/entrypoint.sh /app/docker/entrypoint.sh
RUN chmod +x /app/docker/entrypoint.sh && mkdir -p /app/result /data

ENTRYPOINT ["/app/docker/entrypoint.sh"]
