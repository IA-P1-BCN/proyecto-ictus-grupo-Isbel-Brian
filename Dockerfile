FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY modelos/ ./modelos/
COPY streamlit.py .

ARG MODELOS_URL=""
RUN if [ -n "$MODELOS_URL" ]; then \
        python -c "import urllib.request, zipfile; urllib.request.urlretrieve('$MODELOS_URL', '/tmp/artefactos.zip'); zipfile.ZipFile('/tmp/artefactos.zip').extractall('modelos/')" \
        && rm /tmp/artefactos.zip; \
    elif [ -f modelos/artefactos.zip ]; then \
        python -c "import zipfile; zipfile.ZipFile('modelos/artefactos.zip').extractall('modelos/')" \
        && rm modelos/artefactos.zip; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)" || exit 1

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
