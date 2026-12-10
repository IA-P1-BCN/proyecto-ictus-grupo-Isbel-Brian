import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from src.preprocesado import (
    ajustar_y_transformar,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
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


def construir_red(entrada_dim, random_state=42):
    keras.utils.set_random_seed(random_state)
    red = keras.Sequential(
        [
            keras.layers.Input(shape=(entrada_dim,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="red_ictus",
    )
    red.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return red


def calcular_class_weight(y):
    y = np.asarray(y)
    clases = np.unique(y)
    pesos = compute_class_weight("balanced", classes=clases, y=y)
    return {int(clase): float(peso) for clase, peso in zip(clases, pesos)}


def entrenar_red(
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=100,
    batch_size=32,
    patience=10,
    umbrales=None,
    recall_minimo=0.80,
    random_state=42,
    verbose=0,
):
    red = construir_red(X_train.shape[1], random_state=random_state)
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )
    historial = red.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=calcular_class_weight(y_train),
        callbacks=[early_stopping],
        verbose=verbose,
    )

    y_val_proba = red.predict(X_val, verbose=0).ravel()
    auc_roc = float(roc_auc_score(y_val, y_val_proba))
    tabla_umbrales = evaluar_umbrales(y_val, y_val_proba, umbrales=umbrales)
    umbral_optimo, metricas_optimo = seleccionar_umbral_optimo(
        tabla_umbrales, recall_minimo=recall_minimo
    )

    return {
        "modelo": red,
        "historial": historial,
        "auc_roc_val": auc_roc,
        "tabla_umbrales": tabla_umbrales,
        "umbral_optimo": umbral_optimo,
        "metricas_optimo": metricas_optimo,
    }


def comparar_modelos(resultado_baseline, resultado_red):
    filas = []
    for nombre, resultado in (
        ("baseline", resultado_baseline),
        ("red_neuronal", resultado_red),
    ):
        metricas = resultado["metricas_optimo"]
        filas.append(
            {
                "modelo": nombre,
                "umbral": resultado["umbral_optimo"],
                "auc_roc": resultado["auc_roc_val"],
                "recall": metricas["recall"],
                "precision": metricas["precision"],
                "f1": metricas["f1"],
            }
        )
    return pd.DataFrame(filas)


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

    resultado_red = entrenar_red(X_train_proc, y_train, X_val_proc, y_val)
    print("\nComparacion baseline vs red neuronal en validacion:")
    print(
        comparar_modelos(resultado, resultado_red).to_string(index=False)
    )


if __name__ == "__main__":
    main()
