import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.preprocesado import cargar_datos, dividir_datos

DIRECTORIO_MODELOS = RAIZ / "modelos"
RUTA_DATOS = RAIZ / "data" / "healthcare-dataset-stroke-data.csv"
UMBRAL_CONGELADO = 0.40


def cargar_artefactos(directorio=DIRECTORIO_MODELOS):
    directorio = Path(directorio)
    ruta_config = directorio / "config.json"
    if not ruta_config.is_file():
        raise FileNotFoundError(f"No existe {ruta_config}")

    config = json.loads(ruta_config.read_text(encoding="utf-8"))
    preprocesador = joblib.load(directorio / config["archivo_preprocesador"])
    ruta_modelo = directorio / config["archivo_modelo"]
    if config["tipo_modelo"] == "keras":
        import keras

        modelo = keras.models.load_model(ruta_modelo)
    else:
        modelo = joblib.load(ruta_modelo)
    return config, preprocesador, modelo


def predecir_probabilidades(modelo, tipo_modelo, X):
    if tipo_modelo == "keras":
        return np.ravel(modelo.predict(X, verbose=0))
    return modelo.predict_proba(X)[:, 1]


def evaluar_test(umbral=UMBRAL_CONGELADO, ruta_datos=RUTA_DATOS):
    config, preprocesador, modelo = cargar_artefactos()
    umbral_config = float(config["umbral"])
    if umbral_config != float(umbral):
        raise ValueError(
            f"El umbral congelado ({umbral}) no coincide con config.json "
            f"({umbral_config})."
        )

    datos = cargar_datos(ruta_datos)
    _, _, X_test, _, _, y_test = dividir_datos(datos)
    X_test_proc = preprocesador.transform(X_test)

    y_proba = predecir_probabilidades(modelo, config["tipo_modelo"], X_test_proc)
    y_pred = (y_proba >= float(umbral)).astype(int)

    return {
        "umbral": float(umbral),
        "auc_roc": float(roc_auc_score(y_test, y_proba)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }


def main():
    metricas = evaluar_test()
    print("Evaluacion unica en test (umbral congelado)")
    print(f"Umbral:    {metricas['umbral']:.4f}")
    print(f"AUC-ROC:   {metricas['auc_roc']:.4f}")
    print(f"Recall:    {metricas['recall']:.4f}")
    print(f"Precision: {metricas['precision']:.4f}")
    print(f"F1-score:  {metricas['f1']:.4f}")


if __name__ == "__main__":
    main()
