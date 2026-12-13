# Duet with its own Quarry and Postgres, in one container.
# Built from the bundle deploy/all-in-one/bundle.sh assembles, not from the repo root:
#   app/          Duet (duet/, web/, scenarios/, profiles/, pyproject.toml, uv.lock)
#   app/models/   gate-v4, relevance, rewriter-duet-v5f (the defaults) and their two loader scripts (gitignored in the repo)
#   quarry/       Quarry's API source (quarry/, migrations/, requirements.txt)
#   seed/quarry.sql  a pg_dump of Quarry's schema, loaded on the first boot
FROM python:3.12-slim

# libgomp: OpenMP for onnxruntime and torch. postgresql + pgvector: Quarry's store, local only.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl postgresql postgresql-17-pgvector \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HOME=/opt/hf

# Quarry: CPU torch (the default wheel pulls ~3 GB of CUDA), no docling (only ingestion parses).
COPY quarry/requirements.txt /opt/quarry/requirements.txt
RUN uv venv /opt/quarry/venv \
    && uv pip install --python /opt/quarry/venv torch --index-url https://download.pytorch.org/whl/cpu \
    && grep -v '^docling' /opt/quarry/requirements.txt > /tmp/quarry-req.txt \
    && uv pip install --python /opt/quarry/venv -r /tmp/quarry-req.txt
# Bake the embedder in: without it the first search after each deploy downloads it.
RUN /opt/quarry/venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; S('thenlper/gte-base')"
COPY quarry /opt/quarry

WORKDIR /app
COPY app/pyproject.toml app/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY app ./
COPY seed /seed
COPY start.sh /start.sh

ENV DUET_HOST=0.0.0.0 DUET_DB_PATH=/data/duet.db DUET_QUARRY_URL=http://127.0.0.1:8081
EXPOSE 8080
CMD ["sh", "/start.sh"]
