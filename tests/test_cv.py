import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from src.train import (
    ClasificadorKeras,
    comparar_familias_con_cv,
    evaluar_con_cv,
    modelos_a_comparar,
    resumir_cv,
)


def _datos(n=100, positivos=10, random_state=42):
    rng = np.random.default_rng(random_state)
    X = rng.normal(size=(n, 4))
    y = (rng.random(n) < positivos / n).astype(int)
    y[:positivos] = 1
    return X, y


def test_evaluar_con_cv_devuelve_k_folds():
    X, y = _datos()

    tabla = evaluar_con_cv(LogisticRegression(max_iter=500), X, y, k=5)

    assert len(tabla) == 5
    for columna in (
        "fold",
        "n_val",
        "positivos_val",
        "auc_roc",
        "recall",
        "precision",
        "f1",
    ):
        assert columna in tabla.columns


def test_evaluar_con_cv_estratifica_las_clases():
    X, y = _datos(n=100, positivos=10)

    tabla = evaluar_con_cv(LogisticRegression(max_iter=500), X, y, k=5)

    assert (tabla["positivos_val"] > 0).all()
    assert tabla["n_val"].sum() == 100


def test_evaluar_con_cv_no_ajusta_el_modelo_original():
    X, y = _datos()
    modelo = LogisticRegression(max_iter=500)

    evaluar_con_cv(modelo, X, y, k=3)

    assert not hasattr(modelo, "coef_")


def test_evaluar_con_cv_acepta_dataframe():
    X, y = _datos()
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])

    tabla = evaluar_con_cv(
        LogisticRegression(max_iter=500), df, pd.Series(y), k=3
    )

    assert len(tabla) == 3


def test_resumir_cv_calcula_media_y_std():
    tabla = pd.DataFrame(
        {
            "auc_roc": [0.5, 0.7, 0.9],
            "recall": [1.0, 1.0, 1.0],
            "precision": [0.1, 0.2, 0.3],
            "f1": [0.2, 0.3, 0.4],
        }
    )

    resumen = resumir_cv(tabla)

    assert resumen["auc_roc"]["media"] == pytest.approx(0.7)
    assert resumen["recall"]["std"] == pytest.approx(0.0)
    assert resumen["f1"]["media"] == pytest.approx(0.3)


def test_comparar_familias_con_cv_una_fila_por_modelo():
    X, y = _datos()
    modelos = {
        "logreg": LogisticRegression(max_iter=500),
        "rf": RandomForestClassifier(n_estimators=10, random_state=42),
    }

    tabla = comparar_familias_con_cv(modelos, X, y, k=3)

    assert list(tabla["modelo"]) == ["logreg", "rf"]
    assert "recall_media" in tabla.columns
    assert "f1_std" in tabla.columns


def test_modelos_a_comparar_incluye_tres_familias():
    modelos = modelos_a_comparar()

    assert len(modelos) == 3
    tipos = [type(modelo).__name__ for modelo in modelos.values()]
    assert "LogisticRegression" in tipos
    assert any("Forest" in tipo or "Boosting" in tipo for tipo in tipos)
    assert any("Keras" in tipo for tipo in tipos)


def test_clasificador_keras_expone_predict_proba():
    X, y = _datos(n=60, positivos=12)
    clasificador = ClasificadorKeras(epochs=1, random_state=42)

    clasificador.fit(X, y)
    proba = clasificador.predict_proba(X)

    assert proba.shape == (60, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_clasificador_keras_valida_y_aplica_early_stopping():
    X, y = _datos(n=60, positivos=12)
    clasificador = ClasificadorKeras(epochs=2, random_state=42)

    clasificador.fit(X, y)

    assert "val_loss" in clasificador.modelo_.history.history


def test_evaluar_con_cv_elige_umbral_en_cada_fold():
    X, y = _datos()

    tabla = evaluar_con_cv(LogisticRegression(max_iter=500), X, y, k=3)

    assert "umbral" in tabla.columns
    assert tabla["umbral"].between(0.15, 0.60).all()


def test_evaluar_con_cv_ajusta_el_preprocesador_solo_en_el_fold():
    X, y = _datos(n=60, positivos=12)
    df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    df["categoria"] = np.where(np.arange(len(df)) % 2 == 0, "A", "B")
    preprocesador = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["categoria"])],
        remainder="passthrough",
    )

    tabla = evaluar_con_cv(
        LogisticRegression(max_iter=500), df, y, k=3, preprocesador=preprocesador
    )

    assert len(tabla) == 3
    assert not hasattr(preprocesador, "transformers_")
