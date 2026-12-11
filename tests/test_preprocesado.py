import numpy as np
import pandas as pd
import pytest

from src.preprocesado import (
    COLUMNAS_CATEGORICAS,
    COLUMNAS_NUMERICAS,
    ajustar_y_transformar,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
)


def _fila(**overrides):
    fila = {
        "id": 1,
        "gender": "Female",
        "age": 40.0,
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 90.0,
        "bmi": 25.0,
        "smoking_status": "never smoked",
        "stroke": 0,
    }
    fila.update(overrides)
    return fila


def _features(n, bmi=25.0, gender="Female"):
    filas = []
    for i in range(n):
        valor_bmi = bmi[i] if isinstance(bmi, (list, tuple)) else bmi
        valor_gender = gender[i] if isinstance(gender, (list, tuple)) else gender
        filas.append(
            _fila(
                id=i,
                age=30.0 + i,
                bmi=valor_bmi,
                gender=valor_gender,
                stroke=0,
            )
        )
    return pd.DataFrame(filas).drop(columns=["id", "stroke"])


def test_cargar_datos_elimina_id(tmp_path):
    ruta = tmp_path / "healthcare-dataset-stroke-data.csv"
    pd.DataFrame([_fila(id=7, stroke=1), _fila(id=8)]).to_csv(ruta, index=False)

    datos = cargar_datos(ruta)

    assert "id" not in datos.columns
    assert list(datos["stroke"]) == [1, 0]
    assert set(COLUMNAS_NUMERICAS + COLUMNAS_CATEGORICAS).issubset(datos.columns)


def test_cargar_datos_falla_si_no_existe_el_csv(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar_datos(tmp_path / "no-existe.csv")


def test_cargar_datos_falla_si_falta_la_columna_objetivo(tmp_path):
    ruta = tmp_path / "sin-objetivo.csv"
    pd.DataFrame([_fila()]).drop(columns=["stroke"]).to_csv(ruta, index=False)

    with pytest.raises(ValueError):
        cargar_datos(ruta)


def test_ajustar_y_transformar_falla_si_falta_una_columna_esperada():
    X_train = _features(4)
    X_val = _features(2).drop(columns=["smoking_status"])
    X_test = _features(2)
    preprocesador = construir_preprocesador()

    with pytest.raises(ValueError):
        ajustar_y_transformar(preprocesador, X_train, X_val, X_test)


def test_transformacion_produce_formas_y_tipos_consistentes():
    X_train = _features(6)
    X_val = _features(3)
    X_test = _features(2)
    preprocesador = construir_preprocesador()

    train_t, val_t, test_t = ajustar_y_transformar(
        preprocesador, X_train, X_val, X_test
    )

    assert train_t.shape[0] == len(X_train)
    assert val_t.shape[0] == len(X_val)
    assert test_t.shape[0] == len(X_test)
    assert train_t.shape[1] == val_t.shape[1] == test_t.shape[1]
    for matriz in (train_t, val_t, test_t):
        assert matriz.dtype == np.float64
        assert np.isfinite(matriz).all()


def test_dividir_datos_estratificado_70_15_15():
    filas = [_fila(id=i, stroke=1 if i < 50 else 0, age=float(i)) for i in range(1000)]
    X_train, X_val, X_test, y_train, y_val, y_test = dividir_datos(pd.DataFrame(filas))

    assert len(X_train) == 700
    assert len(X_val) == 150
    assert len(X_test) == 150
    assert "stroke" not in X_train.columns
    assert "id" not in X_train.columns
    for y in (y_train, y_val, y_test):
        assert set(y.unique()) == {0, 1}
        assert y.mean() == pytest.approx(0.05, abs=1 / len(y))


def test_el_imputer_se_ajusta_solo_con_train():
    X_train = _features(5, bmi=[1.0, 1.0, 1.0, 1.0, np.nan])
    X_val = _features(3, bmi=[100.0, 100.0, 100.0])
    X_test = _features(2, bmi=[200.0, 200.0])
    preprocesador = construir_preprocesador()

    train_t, val_t, test_t = ajustar_y_transformar(
        preprocesador, X_train, X_val, X_test
    )

    bmi_idx = COLUMNAS_NUMERICAS.index("bmi")
    mediana = preprocesador.named_transformers_["num"].named_steps["imputer"].statistics_[
        bmi_idx
    ]
    assert mediana == pytest.approx(1.0)
    assert not np.isnan(train_t).any()
    assert not np.isnan(val_t).any()
    assert not np.isnan(test_t).any()


def test_onehot_ignora_categoria_desconocida():
    X_train = _features(4, gender=["Male", "Female", "Male", "Female"])
    X_val = _features(2, gender=["Other", "Female"])
    X_test = _features(2, gender=["Other", "Male"])
    preprocesador = construir_preprocesador()

    _, val_t, test_t = ajustar_y_transformar(preprocesador, X_train, X_val, X_test)

    assert val_t.shape[1] == test_t.shape[1]
    assert val_t.shape[0] == 2
