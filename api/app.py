import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

NOMBRE_MODELO = "Riesgo de Ictus"


def directorio_modelos():
    return Path(os.environ.get("MODELOS_DIR", "modelos"))


def cargar_artefactos(directorio=None):
    directorio = Path(directorio) if directorio else directorio_modelos()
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


@asynccontextmanager
async def lifespan(app):
    try:
        config, preprocesador, modelo = cargar_artefactos()
        app.state.config = config
        app.state.preprocesador = preprocesador
        app.state.modelo = modelo
        app.state.error = None
    except Exception as exc:  # noqa: BLE001
        app.state.config = None
        app.state.preprocesador = None
        app.state.modelo = None
        app.state.error = str(exc)
    yield


app = FastAPI(title=f"API {NOMBRE_MODELO}", lifespan=lifespan)


class Paciente(BaseModel):
    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120, description="Edad en anos")
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    ever_married: Literal["Yes", "No"]
    work_type: Literal[
        "Private", "Self-employed", "Govt_job", "children", "Never_worked"
    ]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(gt=0, le=500, description="Glucosa media mg/dL")
    bmi: float | None = Field(
        default=None, gt=0, le=100, description="Indice de masa corporal"
    )
    smoking_status: Literal["formerly smoked", "never smoked", "smokes", "Unknown"]


class Prediccion(BaseModel):
    probabilidad: float
    prediccion: int
    umbral: float


def _comprobar_artefactos():
    if app.state.modelo is None or app.state.preprocesador is None:
        detalle = app.state.error or "artefactos no cargados"
        raise HTTPException(
            status_code=503, detail=f"Servicio no disponible: {detalle}"
        )


@app.get("/health")
def health():
    _comprobar_artefactos()
    return {
        "status": "ok",
        "modelo": app.state.config["run_name"],
        "umbral": app.state.config["umbral"],
    }


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente):
    _comprobar_artefactos()
    config = app.state.config

    columnas = config["columnas_numericas"] + config["columnas_categoricas"]
    datos = pd.DataFrame([paciente.model_dump()])
    faltan = [columna for columna in columnas if columna not in datos.columns]
    if faltan:
        raise HTTPException(
            status_code=500, detail=f"Faltan columnas esperadas: {faltan}"
        )

    try:
        X = app.state.preprocesador.transform(datos)
        if config["tipo_modelo"] == "keras":
            probabilidad = float(np.ravel(app.state.modelo.predict(X, verbose=0))[0])
        else:
            probabilidad = float(app.state.modelo.predict_proba(X)[0, 1])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Error al predecir: {exc}"
        ) from exc

    umbral = float(config["umbral"])
    return Prediccion(
        probabilidad=probabilidad,
        prediccion=int(probabilidad >= umbral),
        umbral=umbral,
    )
