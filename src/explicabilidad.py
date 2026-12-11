from pathlib import Path

import numpy as np
import pandas as pd


def construir_explainer(modelo, X_fondo):
    import shap

    X_fondo = np.asarray(X_fondo)
    if hasattr(modelo, "coef_"):
        return shap.LinearExplainer(modelo, X_fondo)
    if hasattr(modelo, "estimators_"):
        return shap.TreeExplainer(modelo)
    if hasattr(modelo, "predict_proba"):
        prediccion = lambda x: modelo.predict_proba(x)[:, 1]  # noqa: E731
    else:
        prediccion = lambda x: np.ravel(modelo.predict(x, verbose=0))  # noqa: E731
    return shap.KernelExplainer(prediccion, X_fondo)


def valores_shap(explainer, X):
    valores = explainer.shap_values(np.asarray(X))
    if isinstance(valores, list):
        valores = valores[1] if len(valores) > 1 else valores[0]
    valores = np.asarray(valores)
    if valores.ndim == 3:
        valores = valores[:, :, 1]
    return valores


def factores_principales(valores_fila, columnas, top_n=5):
    serie = pd.Series(np.ravel(valores_fila), index=columnas)
    serie = serie[serie.abs().sort_values(ascending=False).index].head(top_n)
    return [
        {
            "variable": str(nombre),
            "contribucion": float(valor),
            "direccion": "aumenta" if valor > 0 else "reduce",
        }
        for nombre, valor in serie.items()
    ]


def guardar_graficos_shap(valores, X, columnas, directorio):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    X = pd.DataFrame(np.asarray(X), columns=columnas)

    rutas = {}
    for nombre, tipo_grafico in (("summary", "bar"), ("beeswarm", "dot")):
        ruta = directorio / f"shap_{nombre}.png"
        plt.figure()
        shap.summary_plot(valores, X, plot_type=tipo_grafico, show=False)
        plt.tight_layout()
        plt.savefig(ruta, dpi=150, bbox_inches="tight")
        plt.close("all")
        rutas[nombre] = ruta
    return rutas
