# doctranslate engine — build context is the REPO ROOT:
#   docker build -f server/Dockerfile -t doctranslate .
FROM rust:1.100.1-slim AS wheel
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv pkg-config cmake zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY rust rust
COPY babeldoc babeldoc
RUN python3 -m venv /build-env \
    && /build-env/bin/pip install maturin==1.15.0 \
    && /build-env/bin/maturin build --locked --release -i /build-env/bin/python -o /wheels

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data \
    HOME=/data

# ocrmypdf runtime deps + tesseract + fonts (Noto covers Arabic fallback rendering).
#
# tesseract-ocr-ara is not optional: a scanned page is very often MIXED — an
# English handout under an Arabic university header, an instructor's Arabic
# annotations — and tesseract reads Arabic it has no model for as Latin noise
# (`algo Gill`, `sow Josi`, `Pxé`), which the pipeline then translates and
# draws over the reader's own page. Naming a model that is not installed makes
# tesseract exit non-zero, so ocr_prep.tesseract_lang asks `--list-langs`
# first; that is what keeps this line and the code honest with each other.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-ara \
        ghostscript \
        pngquant unpaper qpdf \
        libjpeg62-turbo zlib1g \
        fonts-noto-core fonts-noto-ui-core \
        libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# No office suite here. /v1/convert renders through the shared Gotenberg
# service over HTTP (GOTENBERG_URL, see server/convert.py) — a container that
# already carries LibreOffice for every app on the box. Baking a second copy in
# cost this image ~515 MB and this container a forked soffice per request, out
# of a 3 GB cap the translation pass wants for itself.

WORKDIR /app
COPY server /app/server
COPY --from=wheel /wheels /tmp/wheels

# Every dependency at the version pinned in server/constraints.txt: an
# unpinned rebuild once pulled bitstring 5.0, which broke babeldoc's PDF writer.
RUN pip install -c /app/server/constraints.txt /tmp/wheels/*.whl -r /app/server/requirements.txt \
    && pip check && rm -rf /tmp/wheels

# Pre-download babeldoc assets (fonts + onnx layout model) into the image so
# first boot in prod does not depend on external downloads. babeldoc caches
# under $HOME/.cache/babeldoc; the entrypoint seeds /data from this bake.
RUN HOME=/opt/babeldoc-cache \
    python -c "import babeldoc.assets.assets as a; a.warmup()" \
    && chmod -R a+rX /opt/babeldoc-cache

# Build-time smoke test: import everything the job worker imports and run the
# layout model once. A dependency that no longer imports fails the BUILD here,
# instead of silently killing the worker thread in production.
RUN HOME=/opt/babeldoc-cache python -m server.smoke_imports

# Seed /data cache from the baked assets at container start, then run the API.
COPY server/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

VOLUME /data
EXPOSE 8000
CMD ["/entrypoint.sh"]
