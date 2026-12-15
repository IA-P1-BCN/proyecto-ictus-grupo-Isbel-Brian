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
RUN MODELOS_URL="$MODELOS_URL" python - <<'PY'
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

dst = Path("modelos")
dst.mkdir(exist_ok=True)
local_zip = dst / "artefactos.zip"
url = os.environ.get("MODELOS_URL", "").strip()
zip_path = Path("/tmp/artefactos.zip") if url else local_zip

if url:
    urllib.request.urlretrieve(url, zip_path)
elif not local_zip.is_file():
    raise SystemExit("No hay MODELOS_URL ni modelos/artefactos.zip")

with zipfile.ZipFile(zip_path) as zf:
    entries = [n for n in zf.namelist() if not n.endswith("/")]
    if not entries:
        raise SystemExit("El ZIP de artefactos esta vacio")
    strip_prefix = all(n.startswith("modelos/") for n in entries)
    for name in entries:
        rel = Path(name[len("modelos/"):] if strip_prefix else name)
        if rel.is_absolute() or ".." in rel.parts:
            raise SystemExit(f"Ruta insegura en el ZIP: {name}")
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(name) as source, target.open("wb") as dest:
            shutil.copyfileobj(source, dest)

if not (dst / "config.json").is_file():
    raise SystemExit("Los artefactos no quedaron directamente en modelos/")
if (dst / "modelos").exists():
    raise SystemExit("Estructura duplicada detectada: modelos/modelos")

zip_path.unlink(missing_ok=True)
if local_zip.exists():
    local_zip.unlink()
PY

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)" || exit 1

CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
