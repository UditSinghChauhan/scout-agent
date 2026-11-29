# Scout UI in replay mode: no API keys needed to browse the recorded example runs.
#   docker build -t scout .
#   docker run --rm -p 8501:8501 scout          # then open http://localhost:8501
# Live runs need keys: docker run --env-file .env ... (the image never contains .env).

# --- build: a virtualenv with the pinned deploy set and the Scout wheel ----------------------------
FROM python:3.12-slim AS build

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /src
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY scout ./scout
RUN pip wheel --no-deps --wheel-dir /dist . \
    && pip install --no-deps /dist/*.whl

# --- runtime: the venv, the example runs and the Streamlit config, as a non-root user ---------------
FROM python:3.12-slim

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SCOUT_ENV_FILE=none

RUN useradd --create-home --uid 10001 scout \
    && install -d -o scout -g scout /home/scout/app

COPY --from=build /opt/venv /opt/venv

# An installed Scout keeps data/, runs/ and examples/ in its working directory.
WORKDIR /home/scout/app
COPY --chown=scout:scout examples ./examples
COPY --chown=scout:scout .streamlit ./.streamlit

USER scout
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

CMD ["scout", "ui", "--port", "8501"]
