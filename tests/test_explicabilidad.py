import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.explicabilidad import (
    construir_explainer,
    factores_principales,
    guardar_graficos_shap,
    valores_shap,
)


def _datos(n=80, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n, 4))
    logits = X[:, 0] * 2 + X[:, 1] - X[:, 2] * 0.5
    y = (logits > 0).astype(int)
    return X, y


def _columnas():
    return ["edad", "glucosa", "bmi", "hipertension"]


def test_construir_explainer_y_valores_shap_tienen_forma_de_X():
    X, y = _datos()
    modelo = LogisticRegression(max_iter=1000).fit(X, y)

    explainer = construir_explainer(modelo, X)
    valores = valores_shap(explainer, X[:10])

    assert valores.shape == (10, 4)


def test_factores_principales_ordena_por_contribucion_absoluta():
    valores = np.array([[0.1, -3.0, 0.5, 2.0]])

    factores = factores_principales(valores[0], _columnas(), top_n=3)

    assert [factor["variable"] for factor in factores] == [
        "glucosa",
        "hipertension",
        "bmi",
    ]
    assert factores[0]["contribucion"] == pytest.approx(-3.0)


def test_factores_principales_indica_direccion():
    valores = np.array([[1.5, -0.2, 0.0, 0.0]])

    factores = factores_principales(valores[0], _columnas(), top_n=2)

    assert factores[0]["direccion"] == "aumenta"
    assert factores[1]["direccion"] == "reduce"


def test_guardar_graficos_shap_crea_los_archivos(tmp_path):
    X, y = _datos()
    modelo = LogisticRegression(max_iter=1000).fit(X, y)
    valores = valores_shap(construir_explainer(modelo, X), X)

    rutas = guardar_graficos_shap(valores, X, _columnas(), tmp_path)

    assert rutas["summary"].is_file()
    assert rutas["beeswarm"].is_file()
    assert rutas["summary"].stat().st_size > 0
