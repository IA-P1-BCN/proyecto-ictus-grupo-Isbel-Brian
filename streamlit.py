from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELOS_DIR = BASE_DIR / "modelos"
CONFIG_PATH = MODELOS_DIR / "config.json"

TEST_METRICS = {
    "test_auc_roc": 0.8222,
    "test_recall": 0.8108,
    "test_precision": 0.1158,
    "test_f1": 0.2027,
}

TRAIN_AUC_ROC = 0.8573


@st.cache_resource
def cargar_artefactos() -> tuple[dict, object, object]:
    """Carga la configuracion congelada, el preprocesador y el modelo ganador."""
    with CONFIG_PATH.open(encoding="utf-8") as f:
        config = json.load(f)

    preprocesador = joblib.load(MODELOS_DIR / config["archivo_preprocesador"])
    modelo = joblib.load(MODELOS_DIR / config["archivo_modelo"])
    return config, preprocesador, modelo


def construir_entrada_paciente(
    age: float,
    hypertension: int,
    heart_disease: int,
    avg_glucose_level: float,
    bmi: float,
    gender: str,
    ever_married: str,
    work_type: str,
    residence_type: str,
    smoking_status: str,
) -> pd.DataFrame:
    """Construye un DataFrame de una fila con las columnas clinicas del modelo."""
    return pd.DataFrame(
        [
            {
                "age": float(age),
                "hypertension": int(hypertension),
                "heart_disease": int(heart_disease),
                "avg_glucose_level": float(avg_glucose_level),
                "bmi": float(bmi),
                "gender": gender,
                "ever_married": ever_married,
                "work_type": work_type,
                "Residence_type": residence_type,
                "smoking_status": smoking_status,
            }
        ]
    )


def render_metricas_modelo(config: dict) -> None:
    """Muestra las metricas de validacion y de evaluacion unica en test."""
    st.subheader("Metricas del modelo y comparativa")
    st.caption(
        f"Modelo: `{config['run_name']}` ({config['familia']}) · "
        f"Umbral congelado: `{float(config['umbral']):.2f}`"
    )

    val_metrics = config.get("metricas_validacion", {})
    tabla = pd.DataFrame(
        [
            {
                "Conjunto": "Train",
                "AUC-ROC": f"{TRAIN_AUC_ROC:.4f}",
                "Recall": "—",
                "Precision": "—",
                "F1": "—",
            },
            {
                "Conjunto": "Validacion",
                "AUC-ROC": f"{float(val_metrics.get('val_auc_roc', 0.0)):.4f}",
                "Recall": f"{float(val_metrics.get('val_recall', 0.0)):.4f}",
                "Precision": f"{float(val_metrics.get('val_precision', 0.0)):.4f}",
                "F1": f"{float(val_metrics.get('val_f1', 0.0)):.4f}",
            },
            {
                "Conjunto": "Test (evaluacion unica)",
                "AUC-ROC": f"{TEST_METRICS['test_auc_roc']:.4f}",
                "Recall": f"{TEST_METRICS['test_recall']:.4f}",
                "Precision": f"{TEST_METRICS['test_precision']:.4f}",
                "F1": f"{TEST_METRICS['test_f1']:.4f}",
            },
        ]
    )
    st.dataframe(tabla, use_container_width=True, hide_index=True)

    st.info(
        "Con el umbral `0.40` y `class_weight='balanced'`, el modelo prioriza el "
        "Recall (`0.8108` en test) para detectar posibles casos positivos en un "
        "dataset desbalanceado (~5% de casos positivos), lo que conlleva una "
        "Precision baja (`0.1158`). La diferencia de AUC-ROC entre Train (`0.8573`) "
        f"y Test (`{TEST_METRICS['test_auc_roc']:.4f}`) es de `0.0351` puntos."
    )


def main() -> None:
    st.set_page_config(
        page_title="Estimacion de Riesgo de Ictus",
        page_icon="🩺",
        layout="wide",
    )
    st.title("Estimacion de Riesgo de Ictus")
    st.write(
        "Herramienta de apoyo estadistico basada en el modelo congelado en "
        "`modelos/`. No sustituye una evaluacion medica profesional."
    )

    try:
        config, preprocesador, modelo = cargar_artefactos()
    except FileNotFoundError as exc:
        st.error(f"No se encontraron los artefactos requeridos en `modelos/`: {exc}")
        st.stop()

    umbral = float(config.get("umbral", 0.4))

    with st.form("formulario_paciente"):
        st.subheader("Datos clinicos del paciente")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Edad (age)", min_value=0.0, max_value=120.0, value=55.0, step=1.0)
            avg_glucose_level = st.number_input(
                "Nivel medio de glucosa (avg_glucose_level)",
                min_value=40.0,
                max_value=400.0,
                value=105.0,
                step=0.5,
            )
            bmi = st.number_input("IMC / BMI (bmi)", min_value=10.0, max_value=80.0, value=27.5, step=0.1)

        with col2:
            hypertension = st.selectbox(
                "Hipertension (hypertension)",
                options=[0, 1],
                format_func=lambda x: "Si (1)" if x == 1 else "No (0)",
            )
            heart_disease = st.selectbox(
                "Enfermedad cardiaca (heart_disease)",
                options=[0, 1],
                format_func=lambda x: "Si (1)" if x == 1 else "No (0)",
            )
            gender = st.selectbox("Sexo (gender)", options=["Female", "Male", "Other"])

        with col3:
            ever_married = st.selectbox("Estado civil previo (ever_married)", options=["Yes", "No"])
            work_type = st.selectbox(
                "Tipo de trabajo (work_type)",
                options=["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            )
            residence_type = st.selectbox(
                "Tipo de residencia (Residence_type)",
                options=["Urban", "Rural"],
            )
            smoking_status = st.selectbox(
                "Estado tabaquico (smoking_status)",
                options=["never smoked", "formerly smoked", "smokes", "Unknown"],
            )

        submitted = st.form_submit_button("Calcular probabilidad de ictus", type="primary")

    if submitted:
        df_entrada = construir_entrada_paciente(
            age=age,
            hypertension=hypertension,
            heart_disease=heart_disease,
            avg_glucose_level=avg_glucose_level,
            bmi=bmi,
            gender=gender,
            ever_married=ever_married,
            work_type=work_type,
            residence_type=residence_type,
            smoking_status=smoking_status,
        )
        X_proc = preprocesador.transform(df_entrada)
        probabilidad = float(modelo.predict_proba(X_proc)[0, 1])
        prediccion = int(probabilidad >= umbral)

        st.divider()
        st.subheader("Resultado de la estimacion")
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilidad estimada", f"{probabilidad * 100:.2f}%")
        m2.metric("Umbral aplicado", f"{umbral * 100:.0f}%")
        m3.metric(
            "Nivel de riesgo",
            "Riesgo elevado (>= umbral)" if prediccion == 1 else "Riesgo bajo (< umbral)",
        )

        if prediccion == 1:
            st.warning(
                f"La probabilidad ({probabilidad:.4f}) supera o iguala el umbral "
                f"congelado ({umbral:.2f}). Requiere revision clinica."
            )
        else:
            st.success(
                f"La probabilidad ({probabilidad:.4f}) esta por debajo del umbral "
                f"congelado ({umbral:.2f})."
            )

    st.divider()
    render_metricas_modelo(config)


if __name__ == "__main__":
    main()