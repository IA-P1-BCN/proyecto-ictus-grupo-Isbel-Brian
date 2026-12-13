import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from api.app import app

COLUMNAS_NUMERICAS = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
]
COLUMNAS_CATEGORICAS = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
UMBRAL = 0.4

PACIENTE_VALIDO = {
    "gender": "Male",
    "age": 67.0,
    "hypertension": 1,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.7,
    "bmi": 28.5,
    "smoking_status": "formerly smoked",
}


def _datos_sinteticos(n=40):
    filas = []
    for i in range(n):
        filas.append(
            {
                "gender": "Male" if i % 2 else "Female",
                "age": 30.0 + i,
                "hypertension": i % 2,
                "heart_disease": (i // 3) % 2,
                "ever_married": "Yes" if i % 3 else "No",
                "work_type": "Private" if i % 2 else "Govt_job",
                "Residence_type": "Urban" if i % 2 else "Rural",
                "avg_glucose_level": 70.0 + i * 2,
                "bmi": 20.0 + i * 0.5,
                "smoking_status": "smokes" if i % 2 else "never smoked",
            }
        )
    return pd.DataFrame(filas)


def _crear_artefactos(directorio):
    X = _datos_sinteticos()
    y = (X["age"] > 45).astype(int)

    numericas = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categoricas = Pipeline(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    preprocesador = ColumnTransformer(
        [
            ("num", numericas, COLUMNAS_NUMERICAS),
            ("cat", categoricas, COLUMNAS_CATEGORICAS),
        ],
        sparse_threshold=0,
    )
    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(preprocesador.fit_transform(X), y)

    joblib.dump(preprocesador, directorio / "preprocesador.joblib")
    joblib.dump(modelo, directorio / "modelo_baseline.joblib")
    joblib.dump(preprocesador.transform(X), directorio / "X_fondo.joblib")
    config = {
        "run_name": "fake_logreg",
        "tipo_modelo": "sklearn",
        "archivo_modelo": "modelo_baseline.joblib",
        "archivo_preprocesador": "preprocesador.joblib",
        "umbral": UMBRAL,
        "columnas_numericas": COLUMNAS_NUMERICAS,
        "columnas_categoricas": COLUMNAS_CATEGORICAS,
    }
    (directorio / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    _crear_artefactos(tmp_path)
    monkeypatch.setenv("MODELOS_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def cliente_sin_artefactos(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELOS_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_health_confirma_artefactos_cargados(cliente):
    respuesta = cliente.get("/health")

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["status"] == "ok"
    assert cuerpo["umbral"] == UMBRAL


def test_health_devuelve_503_sin_artefactos(cliente_sin_artefactos):
    respuesta = cliente_sin_artefactos.get("/health")

    assert respuesta.status_code == 503


def test_predict_devuelve_probabilidad_y_prediccion(cliente):
    respuesta = cliente.post("/predict", json=PACIENTE_VALIDO)

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert 0.0 <= cuerpo["probabilidad"] <= 1.0
    assert cuerpo["prediccion"] in (0, 1)
    assert cuerpo["umbral"] == UMBRAL
    assert cuerpo["prediccion"] == int(cuerpo["probabilidad"] >= UMBRAL)


def test_predict_acepta_bmi_nulo(cliente):
    paciente = dict(PACIENTE_VALIDO, bmi=None)

    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 200


def test_predict_rechaza_edad_fuera_de_rango(cliente):
    respuesta = cliente.post("/predict", json=dict(PACIENTE_VALIDO, age=200))

    assert respuesta.status_code == 422


def test_predict_rechaza_genero_invalido(cliente):
    respuesta = cliente.post("/predict", json=dict(PACIENTE_VALIDO, gender="Robot"))

    assert respuesta.status_code == 422


def test_predict_rechaza_glucosa_no_positiva(cliente):
    respuesta = cliente.post("/predict", json=dict(PACIENTE_VALIDO, avg_glucose_level=0))

    assert respuesta.status_code == 422


def test_predict_devuelve_503_sin_artefactos(cliente_sin_artefactos):
    respuesta = cliente_sin_artefactos.post("/predict", json=PACIENTE_VALIDO)

    assert respuesta.status_code == 503


def test_predict_rechaza_campo_faltante(cliente):
    paciente = dict(PACIENTE_VALIDO)
    paciente.pop("age")

    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 422


def test_predict_es_determinista_para_la_misma_entrada(cliente):
    primera = cliente.post("/predict", json=PACIENTE_VALIDO)
    segunda = cliente.post("/predict", json=PACIENTE_VALIDO)

    assert primera.status_code == segunda.status_code == 200
    assert primera.json() == segunda.json()


def test_explain_devuelve_factores_de_riesgo(cliente):
    respuesta = cliente.post("/explain", json=PACIENTE_VALIDO)

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert 0.0 <= cuerpo["probabilidad"] <= 1.0
    assert cuerpo["umbral"] == UMBRAL
    factores = cuerpo["factores_riesgo"]
    assert len(factores) == 5
    for factor in factores:
        assert set(factor) == {"variable", "contribucion", "direccion"}
        assert factor["direccion"] in {"aumenta", "reduce"}
    contribuciones = [abs(factor["contribucion"]) for factor in factores]
    assert contribuciones == sorted(contribuciones, reverse=True)


def test_explain_devuelve_503_sin_fondo(cliente_sin_artefactos):
    respuesta = cliente_sin_artefactos.post("/explain", json=PACIENTE_VALIDO)

    assert respuesta.status_code == 503
