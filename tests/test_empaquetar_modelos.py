import importlib
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

empaquetar_modelos = importlib.import_module("scripts.empaquetar_modelos")


def _crear_modelos(directorio):
    directorio.mkdir(parents=True, exist_ok=True)
    joblib.dump({"paso": "preprocesador"}, directorio / "preprocesador.joblib")
    joblib.dump({"modelo": "baseline"}, directorio / "modelo_baseline.joblib")
    joblib.dump(np.zeros((3, 2)), directorio / "X_fondo.joblib")
    config = {
        "archivo_preprocesador": "preprocesador.joblib",
        "archivo_modelo": "modelo_baseline.joblib",
    }
    (directorio / "config.json").write_text(json.dumps(config), encoding="utf-8")


def test_empaquetar_incluye_todos_los_artefactos(tmp_path):
    modelos = tmp_path / "modelos"
    _crear_modelos(modelos)
    destino = tmp_path / "artefactos.zip"

    ruta = empaquetar_modelos.empaquetar(destino=destino, directorio=modelos)

    assert ruta == destino
    with zipfile.ZipFile(ruta) as paquete:
        assert sorted(paquete.namelist()) == [
            "X_fondo.joblib",
            "config.json",
            "modelo_baseline.joblib",
            "preprocesador.joblib",
        ]


def test_empaquetar_falla_si_faltan_artefactos(tmp_path):
    modelos = tmp_path / "modelos"
    _crear_modelos(modelos)
    (modelos / "modelo_baseline.joblib").unlink()

    with pytest.raises(FileNotFoundError, match="modelo_baseline.joblib"):
        empaquetar_modelos.empaquetar(
            destino=tmp_path / "artefactos.zip", directorio=modelos
        )
