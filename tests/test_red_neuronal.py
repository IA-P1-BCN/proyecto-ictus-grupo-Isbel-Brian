import numpy as np
import pandas as pd
import pytest

from src.train import (
    calcular_class_weight,
    comparar_modelos,
    construir_red,
    entrenar_red,
)


def _datos_sinteticos(n=200, desbalanceo=0.1, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n, 4))
    y = (rng.random(n) < desbalanceo).astype(int)
    y[:5] = 1
    return X, y


def test_construir_red_entrada_y_salida_binaria():
    red = construir_red(entrada_dim=4)

    assert red.input_shape == (None, 4)
    assert red.output_shape == (None, 1)

    probabilidades = red.predict(np.zeros((3, 4)), verbose=0).ravel()
    assert probabilidades.shape == (3,)
    assert ((probabilidades >= 0) & (probabilidades <= 1)).all()


def test_construir_red_usa_dropout():
    red = construir_red(entrada_dim=4)
    capas = [type(capa).__name__ for capa in red.layers]

    assert "Dropout" in capas
    assert capas[-1] == "Dense"


def test_calcular_class_weight_compensa_el_desbalanceo():
    y = np.array([0] * 90 + [1] * 10)

    pesos = calcular_class_weight(y)

    assert set(pesos) == {0, 1}
    assert pesos[1] > pesos[0]
    assert pesos[1] / pesos[0] == pytest.approx(9.0)


def test_entrenar_red_elige_umbral_en_validacion():
    X_train, y_train = _datos_sinteticos(n=200)
    X_val, y_val = _datos_sinteticos(n=80, random_state=7)

    resultado = entrenar_red(
        X_train, y_train, X_val, y_val, epochs=2, verbose=0
    )

    for clave in (
        "modelo",
        "historial",
        "auc_roc_val",
        "tabla_umbrales",
        "umbral_optimo",
        "metricas_optimo",
    ):
        assert clave in resultado
    assert 0.15 <= resultado["umbral_optimo"] <= 0.60
    assert 0.0 <= resultado["auc_roc_val"] <= 1.0
    assert "val_loss" in resultado["historial"].history


def test_comparar_modelos_ordena_baseline_y_red():
    baseline = {
        "umbral_optimo": 0.4,
        "auc_roc_val": 0.80,
        "metricas_optimo": {"recall": 0.83, "precision": 0.10, "f1": 0.18},
    }
    red = {
        "umbral_optimo": 0.35,
        "auc_roc_val": 0.82,
        "metricas_optimo": {"recall": 0.85, "precision": 0.12, "f1": 0.21},
    }

    tabla = comparar_modelos(baseline, red)

    assert isinstance(tabla, pd.DataFrame)
    assert list(tabla["modelo"]) == ["baseline", "red_neuronal"]
    assert list(tabla.columns) == [
        "modelo",
        "umbral",
        "auc_roc",
        "recall",
        "precision",
        "f1",
    ]
    assert tabla.loc[tabla["modelo"] == "red_neuronal", "f1"].item() == pytest.approx(
        0.21
    )
