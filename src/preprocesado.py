from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
