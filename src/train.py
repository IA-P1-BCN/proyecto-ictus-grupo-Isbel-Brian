from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
COLUMNA_OBJETIVO = "stroke"
COLUMNA_ID = "id"
RUTA_DATOS = "data/healthcare-dataset-stroke-data.csv"


def cargar_datos(ruta=RUTA_DATOS):
    path = Path(ruta)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontro el dataset: {path}")
    datos = pd.read_csv(path)
    if COLUMNA_ID not in datos.columns:
        raise ValueError(f"El dataset no contiene la columna '{COLUMNA_ID}'.")
    if COLUMNA_OBJETIVO not in datos.columns:
        raise ValueError(f"El dataset no contiene la columna '{COLUMNA_OBJETIVO}'.")
    return datos.drop(columns=[COLUMNA_ID])


def dividir_datos(datos, test_size=0.15, val_size=0.15, random_state=42):
    if COLUMNA_OBJETIVO not in datos.columns:
        raise ValueError(f"Falta la columna objetivo '{COLUMNA_OBJETIVO}'.")
    if not 0 < test_size < 1 or not 0 < val_size < 1 or test_size + val_size >= 1:
        raise ValueError("test_size y val_size deben dejar hueco para train.")

    columnas_a_quitar = [COLUMNA_OBJETIVO]
    if COLUMNA_ID in datos.columns:
        columnas_a_quitar.append(COLUMNA_ID)
    X = datos.drop(columns=columnas_a_quitar)
    y = datos[COLUMNA_OBJETIVO]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_size / (1 - test_size),
        stratify=y_trainval,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def construir_preprocesador():
    numericas = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categoricas = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numericas, COLUMNAS_NUMERICAS),
            ("cat", categoricas, COLUMNAS_CATEGORICAS),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def ajustar_y_transformar(preprocesador, X_train, X_val, X_test):
    esperadas = COLUMNAS_NUMERICAS + COLUMNAS_CATEGORICAS
    for nombre, conjunto in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        faltan = [columna for columna in esperadas if columna not in conjunto.columns]
        if faltan:
            raise ValueError(f"{nombre} no contiene las columnas: {faltan}")
    preprocesador.fit(X_train)
    return (
        preprocesador.transform(X_train),
        preprocesador.transform(X_val),
        preprocesador.transform(X_test),
    )


def evaluar_umbrales(y_true, y_proba, umbrales=None):
    if umbrales is None:
        umbrales = np.round(np.arange(0.15, 0.61, 0.05), 2)

    resultados = []
    for umbral in umbrales:
        y_pred = (y_proba >= umbral).astype(int)
        resultados.append(
            {
                "umbral": float(umbral),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    return pd.DataFrame(resultados)


def seleccionar_umbral_optimo(tabla_umbrales, recall_minimo=0.80):
    candidatos = tabla_umbrales[tabla_umbrales["recall"] >= recall_minimo]
    if candidatos.empty:
        fila = tabla_umbrales.sort_values(
            by=["recall", "f1"], ascending=[False, False]
        ).iloc[0]
    else:
        fila = candidatos.sort_values(
            by=["f1", "recall"], ascending=[False, False]
        ).iloc[0]
    return float(fila["umbral"]), fila.to_dict()


def entrenar_baseline(
    X_train,
    y_train,
    X_val,
    y_val,
    umbrales=None,
    recall_minimo=0.80,
    random_state=42,
):
    modelo = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    modelo.fit(X_train, y_train)

    y_val_proba = modelo.predict_proba(X_val)[:, 1]
    auc_roc = float(roc_auc_score(y_val, y_val_proba))
    tabla_umbrales = evaluar_umbrales(y_val, y_val_proba, umbrales=umbrales)
    umbral_optimo, metricas_optimo = seleccionar_umbral_optimo(
        tabla_umbrales, recall_minimo=recall_minimo
    )

    return {
        "modelo": modelo,
        "auc_roc_val": auc_roc,
        "tabla_umbrales": tabla_umbrales,
        "umbral_optimo": umbral_optimo,
        "metricas_optimo": metricas_optimo,
    }


def main():
    datos = cargar_datos()
    X_train, X_val, X_test, y_train, y_val, _ = dividir_datos(datos)
    preprocesador = construir_preprocesador()
    X_train_proc, X_val_proc, _ = ajustar_y_transformar(
        preprocesador, X_train, X_val, X_test
    )

    resultado = entrenar_baseline(X_train_proc, y_train, X_val_proc, y_val)
    print(f"AUC-ROC en validacion: {resultado['auc_roc_val']:.4f}\n")
    print("Barrido de umbrales en validacion:")
    print(resultado["tabla_umbrales"].to_string(index=False))
    print("\nUmbral seleccionado:", resultado["umbral_optimo"])
    print("Metricas con umbral seleccionado:", resultado["metricas_optimo"])


if __name__ == "__main__":
    main()
    