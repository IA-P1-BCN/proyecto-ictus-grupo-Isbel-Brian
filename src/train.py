import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from src.preprocesado import (
    COLUMNAS_CATEGORICAS,
    COLUMNAS_NUMERICAS,
    ajustar_y_transformar,
    cargar_datos,
    construir_preprocesador,
    dividir_datos,
)

from src.explicabilidad import (
    construir_explainer,
    guardar_graficos_shap,
    valores_shap,
)

NOMBRE_EXPERIMENTO = "riesgo-ictus-f5"
DIRECTORIO_MODELOS = Path("modelos")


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


def calcular_metricas_binarias(y_true, y_proba, umbral):
    y_pred = (y_proba >= umbral).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, y_proba)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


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


def construir_red(entrada_dim, capas=(64, 32), dropout=0.3, random_state=42):
    import keras

    keras.utils.set_random_seed(random_state)
    red = keras.Sequential(name="red_ictus")
    red.add(keras.layers.Input(shape=(entrada_dim,)))
    for unidades in capas:
        red.add(keras.layers.Dense(unidades, activation="relu"))
        if dropout > 0:
            red.add(keras.layers.Dropout(dropout))
    red.add(keras.layers.Dense(1, activation="sigmoid"))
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
    import keras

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


def construir_mlp_keras(input_dim, capas=(64, 32), dropout=0.3, learning_rate=1e-3):
    import keras

    modelo = keras.Sequential([keras.layers.Input(shape=(input_dim,))])
    for unidades in capas:
        modelo.add(keras.layers.Dense(unidades, activation="relu"))
        if dropout > 0:
            modelo.add(keras.layers.Dropout(dropout))
    modelo.add(keras.layers.Dense(1, activation="sigmoid"))
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return modelo


def ejecutar_experimentos_mlflow(
    X_train,
    y_train,
    X_val,
    y_val,
    nombre_experimento=NOMBRE_EXPERIMENTO,
    tracking_uri="sqlite:///mlflow.db",
    random_state=42,
):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(nombre_experimento)

    clases = np.array([0, 1])
    pesos = compute_class_weight(class_weight="balanced", classes=clases, y=y_train)
    class_weight_dict = {0: float(pesos[0]), 1: float(pesos[1])}

    experimentos = [
        {
            "run_name": "01_logreg_balanced_u040",
            "tipo_modelo": "sklearn",
            "familia": "LogisticRegression",
            "params": {"C": 1.0, "class_weight": "balanced", "umbral": 0.40},
        },
        {
            "run_name": "02_logreg_c01_balanced_u040",
            "tipo_modelo": "sklearn",
            "familia": "LogisticRegression",
            "params": {"C": 0.1, "class_weight": "balanced", "umbral": 0.40},
        },
        {
            "run_name": "03_random_forest_balanced_u035",
            "tipo_modelo": "sklearn",
            "familia": "RandomForestClassifier",
            "params": {
                "n_estimators": 200,
                "max_depth": 6,
                "class_weight": "balanced",
                "umbral": 0.35,
            },
        },
        {
            "run_name": "04_mlp_keras_64_32_u040",
            "tipo_modelo": "keras",
            "familia": "MLP_Keras",
            "params": {
                "capas": "64-32",
                "dropout": 0.3,
                "learning_rate": 1e-3,
                "epochs": 40,
                "batch_size": 32,
                "class_weight": "balanced",
                "umbral": 0.40,
            },
        },
        {
            "run_name": "05_mlp_keras_128_64_32_u035",
            "tipo_modelo": "keras",
            "familia": "MLP_Keras",
            "params": {
                "capas": "128-64-32",
                "dropout": 0.4,
                "learning_rate": 5e-4,
                "epochs": 50,
                "batch_size": 32,
                "class_weight": "balanced",
                "umbral": 0.35,
            },
        },
    ]

    resultados_runs = []

    for exp in experimentos:
        with mlflow.start_run(run_name=exp["run_name"]) as run:
            params = exp["params"]
            umbral = params["umbral"]
            mlflow.log_params(
                {
                    "tipo_modelo": exp["tipo_modelo"],
                    "familia": exp["familia"],
                    **params,
                }
            )

            if exp["familia"] == "LogisticRegression":
                modelo = LogisticRegression(
                    C=params["C"],
                    class_weight=params["class_weight"],
                    max_iter=1000,
                    random_state=random_state,
                )
                modelo.fit(X_train, y_train)
                train_proba = modelo.predict_proba(X_train)[:, 1]
                val_proba = modelo.predict_proba(X_val)[:, 1]
                mlflow.sklearn.log_model(modelo, name="model")

            elif exp["familia"] == "RandomForestClassifier":
                modelo = RandomForestClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    class_weight=params["class_weight"],
                    random_state=random_state,
                )
                modelo.fit(X_train, y_train)
                train_proba = modelo.predict_proba(X_train)[:, 1]
                val_proba = modelo.predict_proba(X_val)[:, 1]
                mlflow.sklearn.log_model(
                    modelo,
                    name="model",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )

            else:
                import keras
                import mlflow.keras

                keras.utils.set_random_seed(random_state)
                capas_tupla = tuple(int(x) for x in params["capas"].split("-"))
                modelo = construir_mlp_keras(
                    input_dim=X_train.shape[1],
                    capas=capas_tupla,
                    dropout=params["dropout"],
                    learning_rate=params["learning_rate"],
                )
                early_stop = keras.callbacks.EarlyStopping(
                    monitor="val_auc",
                    mode="max",
                    patience=8,
                    restore_best_weights=True,
                )
                modelo.fit(
                    X_train,
                    y_train,
                    validation_data=(X_val, y_val),
                    epochs=params["epochs"],
                    batch_size=params["batch_size"],
                    class_weight=class_weight_dict,
                    callbacks=[early_stop],
                    verbose=0,
                )
                train_proba = modelo.predict(X_train, verbose=0).ravel()
                val_proba = modelo.predict(X_val, verbose=0).ravel()
                mlflow.keras.log_model(modelo, name="model")

            metricas_train = calcular_metricas_binarias(y_train, train_proba, umbral)
            metricas_val = calcular_metricas_binarias(y_val, val_proba, umbral)

            mlflow.log_metrics(
                {
                    **{f"train_{k}": v for k, v in metricas_train.items()},
                    **{f"val_{k}": v for k, v in metricas_val.items()},
                }
            )

            resultados_runs.append(
                {
                    "run_id": run.info.run_id,
                    "run_name": exp["run_name"],
                    "tipo_modelo": exp["tipo_modelo"],
                    "familia": exp["familia"],
                    "umbral": umbral,
                    "modelo": modelo,
                    **{f"train_{k}": v for k, v in metricas_train.items()},
                    **{f"val_{k}": v for k, v in metricas_val.items()},
                }
            )

    return resultados_runs


def seleccionar_modelo_ganador(resultados_runs, recall_minimo=0.80):
    df = pd.DataFrame(resultados_runs)
    candidatos = df[df["val_recall"] >= recall_minimo]
    if candidatos.empty:
        ganador_row = df.sort_values(
            by=["val_recall", "val_f1", "val_auc_roc"], ascending=[False, False, False]
        ).iloc[0]
    else:
        ganador_row = candidatos.sort_values(
            by=["val_f1", "val_auc_roc", "val_recall"], ascending=[False, False, False]
        ).iloc[0]

    for item in resultados_runs:
        if item["run_id"] == ganador_row["run_id"]:
            return item
    raise RuntimeError("No se pudo recuperar el modelo ganador.")


def exportar_artefactos_produccion(
    ganador,
    preprocesador,
    directorio_salida=DIRECTORIO_MODELOS,
):
    directorio = Path(directorio_salida)
    directorio.mkdir(parents=True, exist_ok=True)

    ruta_preprocesador = directorio / "preprocesador.joblib"
    joblib.dump(preprocesador, ruta_preprocesador)

    if ganador["tipo_modelo"] == "keras":
        nombre_archivo_modelo = "modelo.keras"
        ruta_modelo = directorio / nombre_archivo_modelo
        ganador["modelo"].save(ruta_modelo)
    else:
        nombre_archivo_modelo = "modelo_baseline.joblib"
        ruta_modelo = directorio / nombre_archivo_modelo
        joblib.dump(ganador["modelo"], ruta_modelo)

    config = {
        "experimento_mlflow": NOMBRE_EXPERIMENTO,
        "run_id": ganador["run_id"],
        "run_name": ganador["run_name"],
        "tipo_modelo": ganador["tipo_modelo"],
        "familia": ganador["familia"],
        "archivo_modelo": nombre_archivo_modelo,
        "archivo_preprocesador": "preprocesador.joblib",
        "umbral": float(ganador["umbral"]),
        "columnas_numericas": COLUMNAS_NUMERICAS,
        "columnas_categoricas": COLUMNAS_CATEGORICAS,
        "metricas_validacion": {
            "val_auc_roc": float(ganador["val_auc_roc"]),
            "val_recall": float(ganador["val_recall"]),
            "val_precision": float(ganador["val_precision"]),
            "val_f1": float(ganador["val_f1"]),
        },
    }

    ruta_config = directorio / "config.json"
    ruta_config.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return ruta_modelo, ruta_preprocesador, ruta_config


def verificar_carga_artefactos(X_muestra, directorio_salida=DIRECTORIO_MODELOS):
    directorio = Path(directorio_salida)
    config = json.loads((directorio / "config.json").read_text(encoding="utf-8"))
    preprocesador = joblib.load(directorio / config["archivo_preprocesador"])
    X_proc = preprocesador.transform(X_muestra)

    ruta_modelo = directorio / config["archivo_modelo"]
    if config["tipo_modelo"] == "keras":
        import keras

        modelo = keras.models.load_model(ruta_modelo)
        probas = modelo.predict(X_proc, verbose=0).ravel()
    else:
        modelo = joblib.load(ruta_modelo)
        probas = modelo.predict_proba(X_proc)[:, 1]

    preds = (probas >= config["umbral"]).astype(int)
    return config, probas, preds


class ClasificadorKeras(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        capas=(64, 32),
        dropout=0.3,
        epochs=30,
        batch_size=32,
        paciencia=10,
        validacion=0.15,
        random_state=42,
    ):
        self.capas = capas
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.paciencia = paciencia
        self.validacion = validacion
        self.random_state = random_state

    def fit(self, X, y):
        import keras

        y = np.asarray(y)
        X_ajuste, X_val, y_ajuste, y_val = train_test_split(
            X,
            y,
            test_size=self.validacion,
            stratify=y,
            random_state=self.random_state,
        )
        self.modelo_ = construir_red(
            X.shape[1],
            capas=self.capas,
            dropout=self.dropout,
            random_state=self.random_state,
        )
        self.modelo_.fit(
            X_ajuste,
            y_ajuste,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=calcular_class_weight(y_ajuste),
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.paciencia,
                    restore_best_weights=True,
                )
            ],
            verbose=0,
        )
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        proba = np.ravel(self.modelo_.predict(X, verbose=0))
        return np.column_stack([1 - proba, proba])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _seleccionar_filas(conjunto, indices):
    if hasattr(conjunto, "iloc"):
        return conjunto.iloc[indices]
    return conjunto[indices]


def evaluar_con_cv(
    modelo, X, y, k=5, umbral=None, random_state=42, preprocesador=None
):
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    filas = []
    for fold, (idx_train, idx_val) in enumerate(skf.split(X, y), start=1):
        X_train_fold = _seleccionar_filas(X, idx_train)
        X_val_fold = _seleccionar_filas(X, idx_val)
        y_train_fold = y[idx_train]
        y_val = y[idx_val]

        modelo_fold = clone(modelo)
        if preprocesador is not None:
            modelo_fold = Pipeline(
                [("preprocesador", clone(preprocesador)), ("modelo", modelo_fold)]
            )
        modelo_fold.fit(X_train_fold, y_train_fold)

        y_proba_train = modelo_fold.predict_proba(X_train_fold)[:, 1]
        y_proba = modelo_fold.predict_proba(X_val_fold)[:, 1]
        umbral_fold = (
            float(umbral)
            if umbral is not None
            else seleccionar_umbral_optimo(
                evaluar_umbrales(y_train_fold, y_proba_train)
            )[0]
        )
        y_pred = (y_proba >= umbral_fold).astype(int)
        auc_roc = (
            float(roc_auc_score(y_val, y_proba))
            if len(np.unique(y_val)) > 1
            else float("nan")
        )
        filas.append(
            {
                "fold": fold,
                "n_val": len(idx_val),
                "positivos_val": int(y_val.sum()),
                "umbral": umbral_fold,
                "auc_roc": auc_roc,
                "recall": float(recall_score(y_val, y_pred, zero_division=0)),
                "precision": float(precision_score(y_val, y_pred, zero_division=0)),
                "f1": float(f1_score(y_val, y_pred, zero_division=0)),
            }
        )
    return pd.DataFrame(filas)


def resumir_cv(tabla_folds):
    resumen = {}
    for metrica in ("auc_roc", "recall", "precision", "f1"):
        resumen[metrica] = {
            "media": float(tabla_folds[metrica].mean()),
            "std": float(tabla_folds[metrica].std()),
        }
    return resumen


def comparar_familias_con_cv(
    modelos, X, y, k=5, umbral=None, random_state=42, preprocesador=None
):
    filas = []
    for nombre, modelo in modelos.items():
        tabla_folds = evaluar_con_cv(
            modelo,
            X,
            y,
            k=k,
            umbral=umbral,
            random_state=random_state,
            preprocesador=preprocesador,
        )
        resumen = resumir_cv(tabla_folds)
        fila = {
            "modelo": nombre,
            "k": k,
            "umbral": float(tabla_folds["umbral"].mean()),
            "umbral_std": float(tabla_folds["umbral"].std()),
        }
        for metrica, valores in resumen.items():
            fila[f"{metrica}_media"] = valores["media"]
            fila[f"{metrica}_std"] = valores["std"]
        filas.append(fila)
    return pd.DataFrame(filas)


def modelos_a_comparar(random_state=42):
    return {
        "logreg": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=random_state,
        ),
        "red_keras": ClasificadorKeras(epochs=30, random_state=random_state),
    }


def registrar_cv_en_mlflow(
    tabla_resumen,
    nombre_experimento=NOMBRE_EXPERIMENTO,
    tracking_uri="sqlite:///mlflow.db",
):
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(nombre_experimento)
    columnas_metrica = [
        columna
        for columna in tabla_resumen.columns
        if columna.endswith(("_media", "_std"))
    ]
    for _, fila in tabla_resumen.iterrows():
        with mlflow.start_run(run_name=f"cv_{fila['modelo']}"):
            mlflow.log_params(
                {
                    "modelo": fila["modelo"],
                    "k": int(fila["k"]),
                    "umbral": float(fila["umbral"]),
                }
            )
            mlflow.log_metrics(
                {columna: float(fila[columna]) for columna in columnas_metrica}
            )


def main(ejecutar_cv=False):
    datos = cargar_datos()
    X_train, X_val, X_test, y_train, y_val, _ = dividir_datos(datos)
    preprocesador = construir_preprocesador()
    X_train_proc, X_val_proc, _ = ajustar_y_transformar(
        preprocesador, X_train, X_val, X_test
    )

    resultados = ejecutar_experimentos_mlflow(
        X_train_proc, y_train, X_val_proc, y_val
    )
    resumen = pd.DataFrame(resultados)[
        [
            "run_name",
            "tipo_modelo",
            "umbral",
            "train_auc_roc",
            "val_auc_roc",
            "val_recall",
            "val_precision",
            "val_f1",
        ]
    ]
    print("\nResumen de experimentos registrados en MLflow:")
    print(resumen.to_string(index=False))

    ganador = seleccionar_modelo_ganador(resultados)
    exportar_artefactos_produccion(ganador, preprocesador)
    config, probas, preds = verificar_carga_artefactos(X_val.iloc[:5])

    print(f"\nModelo ganador exportado: {config['run_name']} ({config['archivo_modelo']})")
    print("Verificacion de inferencia desde modelos/ (primeras 5 muestras val):")
    print("Probabilidades:", np.round(probas, 4).tolist())
    print("Predicciones:", preds.tolist())

    if ejecutar_cv:
        resumen_cv = comparar_familias_con_cv(
            modelos_a_comparar(),
            X_train,
            y_train,
            preprocesador=construir_preprocesador(),
        )
        print("\nValidacion cruzada (StratifiedKFold k=5) sobre train:")
        print(resumen_cv.to_string(index=False))
        registrar_cv_en_mlflow(resumen_cv)

    muestra_fondo = X_train_proc[:200]
    joblib.dump(muestra_fondo, DIRECTORIO_MODELOS / "X_fondo.joblib")
    explainer = construir_explainer(ganador["modelo"], muestra_fondo)
    valores = valores_shap(explainer, X_val_proc)
    columnas_proc = [str(c) for c in preprocesador.get_feature_names_out()]
    rutas_shap = guardar_graficos_shap(
        valores, X_val_proc, columnas_proc, Path("reports")
    )
    print("\nGraficos SHAP guardados:", {k: str(v) for k, v in rutas_shap.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrena, exporta y evalua el modelo de riesgo de ictus."
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help=(
            "Ejecuta la validacion cruzada comparativa (lenta) y la registra "
            "en MLflow."
        ),
    )
    main(ejecutar_cv=parser.parse_args().cv)
