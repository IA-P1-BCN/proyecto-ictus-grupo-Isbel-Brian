import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.preprocesado import (
    COLUMNAS_CATEGORICAS,
    COLUMNAS_NUMERICAS,
    cargar_datos,
    dividir_datos,
)

RAIZ = Path(__file__).resolve().parents[1]
DIRECTORIO_MODELOS = RAIZ / "modelos"
RUTA_CONFIG = DIRECTORIO_MODELOS / "config.json"
RUTA_DATOS = RAIZ / "data" / "healthcare-dataset-stroke-data.csv"
RUTA_SCRIPT = RAIZ / "scripts" / "evaluar_test.py"
UMBRAL_CONGELADO = 0.40


def _cargar_config():
    return json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))


def _ruta_modelo(config):
    return DIRECTORIO_MODELOS / config["archivo_modelo"]


def _cargar_modelo(config):
    if config["tipo_modelo"] == "keras":
        keras = pytest.importorskip("keras")
        return keras.models.load_model(_ruta_modelo(config))
    return joblib.load(_ruta_modelo(config))


def _probabilidades(modelo, tipo_modelo, X):
    if tipo_modelo == "keras":
        return np.ravel(modelo.predict(X, verbose=0))
    return modelo.predict_proba(X)[:, 1]


def _hash(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def config():
    return _cargar_config()


@pytest.fixture(scope="module")
def artefactos(config):
    ruta_preprocesador = DIRECTORIO_MODELOS / config["archivo_preprocesador"]
    for ruta in (ruta_preprocesador, _ruta_modelo(config), RUTA_DATOS):
        if not ruta.is_file():
            pytest.skip(f"No existe el artefacto necesario: {ruta}")

    preprocesador = joblib.load(ruta_preprocesador)
    modelo = _cargar_modelo(config)
    datos = cargar_datos(RUTA_DATOS)
    _, _, X_test, _, _, y_test = dividir_datos(datos)
    return config, preprocesador, modelo, X_test, y_test


def test_config_congela_umbral_y_columnas(config):
    assert config["umbral"] == pytest.approx(UMBRAL_CONGELADO)
    assert config["tipo_modelo"] in {"sklearn", "keras"}
    assert config["archivo_preprocesador"] == "preprocesador.joblib"
    assert config["columnas_numericas"] == COLUMNAS_NUMERICAS
    assert config["columnas_categoricas"] == COLUMNAS_CATEGORICAS


def test_preprocesador_transformar_test_con_formas_y_tipos_consistentes(artefactos):
    _, preprocesador, _, X_test, y_test = artefactos
    X_test_proc = preprocesador.transform(X_test)

    assert X_test_proc.shape[0] == len(X_test) == len(y_test)
    assert X_test_proc.shape[1] > 0
    assert X_test_proc.dtype == np.float64
    assert np.isfinite(X_test_proc).all()


def test_modelo_produce_probabilidades_validas_y_deterministas(artefactos):
    config, preprocesador, modelo, X_test, _ = artefactos
    X_test_proc = preprocesador.transform(X_test)

    proba_1 = _probabilidades(modelo, config["tipo_modelo"], X_test_proc)
    proba_2 = _probabilidades(modelo, config["tipo_modelo"], X_test_proc)

    assert proba_1.shape == (len(X_test),)
    assert np.all((proba_1 >= 0.0) & (proba_1 <= 1.0))
    np.testing.assert_allclose(proba_1, proba_2)


def test_umbral_congelado_genera_predicciones_binarias_deterministas(artefactos):
    config, preprocesador, modelo, X_test, _ = artefactos
    X_test_proc = preprocesador.transform(X_test)
    proba = _probabilidades(modelo, config["tipo_modelo"], X_test_proc)

    pred_1 = (proba >= UMBRAL_CONGELADO).astype(int)
    pred_2 = (proba >= UMBRAL_CONGELADO).astype(int)

    assert pred_1.shape == proba.shape
    assert set(np.unique(pred_1)).issubset({0, 1})
    assert np.array_equal(pred_1, pred_2)
    assert np.array_equal(pred_1, (proba >= config["umbral"]).astype(int))


def test_script_evaluar_test_si_existe_no_modifica_artefactos(artefactos):
    config, _, _, _, _ = artefactos
    if not RUTA_SCRIPT.is_file():
        pytest.skip("scripts/evaluar_test.py no existe en esta rama")

    rutas = (DIRECTORIO_MODELOS / config["archivo_preprocesador"], _ruta_modelo(config))
    hashes_antes = {ruta: _hash(ruta) for ruta in rutas}

    spec = importlib.util.spec_from_file_location("evaluar_test", RUTA_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    metricas = modulo.evaluar_test(umbral=UMBRAL_CONGELADO)

    assert {ruta: _hash(ruta) for ruta in rutas} == hashes_antes
    assert metricas["umbral"] == pytest.approx(UMBRAL_CONGELADO)
    for clave in ("auc_roc", "recall", "precision", "f1"):
        assert 0.0 <= metricas[clave] <= 1.0
