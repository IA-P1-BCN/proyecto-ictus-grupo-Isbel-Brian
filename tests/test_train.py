import pandas as pd
import pytest

from src.train import evaluar_umbrales, seleccionar_umbral_optimo


def test_evaluar_umbrales_calcula_metricas_por_umbral():
    y_true = pd.Series([0, 0, 1, 1])
    y_proba = pd.Series([0.2, 0.4, 0.6, 0.8])

    tabla = evaluar_umbrales(y_true, y_proba, umbrales=[0.5])

    assert list(tabla.columns) == ["umbral", "recall", "precision", "f1"]
    fila = tabla.iloc[0]
    assert fila["umbral"] == pytest.approx(0.5)
    assert fila["recall"] == pytest.approx(1.0)
    assert fila["precision"] == pytest.approx(1.0)
    assert fila["f1"] == pytest.approx(1.0)


def test_evaluar_umbrales_usa_zero_division_cuando_no_hay_positivos():
    y_true = pd.Series([1, 1])
    y_proba = pd.Series([0.1, 0.2])

    tabla = evaluar_umbrales(y_true, y_proba, umbrales=[0.5])

    assert tabla.iloc[0]["recall"] == pytest.approx(0.0)
    assert tabla.iloc[0]["precision"] == pytest.approx(0.0)
    assert tabla.iloc[0]["f1"] == pytest.approx(0.0)


def test_seleccionar_umbral_optimo_elige_mayor_f1_entre_candidatos_validos():
    tabla = pd.DataFrame(
        [
            {"umbral": 0.2, "recall": 0.90, "precision": 0.10, "f1": 0.18},
            {"umbral": 0.3, "recall": 0.85, "precision": 0.20, "f1": 0.32},
            {"umbral": 0.4, "recall": 0.60, "precision": 0.50, "f1": 0.55},
        ]
    )

    umbral, metricas = seleccionar_umbral_optimo(tabla, recall_minimo=0.80)

    assert umbral == pytest.approx(0.3)
    assert metricas["f1"] == pytest.approx(0.32)
    assert metricas["recall"] == pytest.approx(0.85)


def test_seleccionar_umbral_optimo_sin_candidatos_usa_mejor_recall():
    tabla = pd.DataFrame(
        [
            {"umbral": 0.2, "recall": 0.70, "precision": 0.10, "f1": 0.18},
            {"umbral": 0.3, "recall": 0.75, "precision": 0.20, "f1": 0.30},
            {"umbral": 0.4, "recall": 0.50, "precision": 0.50, "f1": 0.50},
        ]
    )

    umbral, metricas = seleccionar_umbral_optimo(tabla, recall_minimo=0.80)

    assert umbral == pytest.approx(0.3)
    assert metricas["recall"] == pytest.approx(0.75)
