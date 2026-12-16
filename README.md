# Predicción de Riesgo de Ictus

Proyecto de clasificación binaria para estimar el riesgo de ictus a partir de variables clínicas y demográficas de pacientes. Incluye un pipeline de preprocesado reproducible, un modelo baseline, una red neuronal Keras, seguimiento de experimentos con MLflow, una API REST con FastAPI y un dashboard en Streamlit.

## Tabla de contenidos

- [Conjunto de datos](#conjunto-de-datos)
- [Requisitos](#requisitos)
- [Instalación paso a paso](#instalación-paso-a-paso)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Uso](#uso)
- [Modelo y resultados](#modelo-y-resultados)
- [Evaluación Final en Test](#evaluación-final-en-test-modelo-congelado)
- [Despliegue en Render](#despliegue-en-render)
- [Flujo de trabajo](#flujo-de-trabajo)

## Conjunto de datos

Se usa el **Stroke Prediction Dataset** (~5.110 registros, 12 columnas, ~5 % de casos positivos de ictus).

El CSV **no se sube al repositorio** (está en `.gitignore`). Cada integrante debe descargarlo y colocarlo en local en:

```
data/healthcare-dataset-stroke-data.csv
```

Lo puedes descargar desde Kaggle (*Stroke Prediction Dataset*, de fedesoriano) o desde un mirror del mismo dataset.

## Requisitos

- Python 3.11 o superior (probado con 3.14).
- Las dependencias de `requirements.txt`:

```
pandas, numpy, scikit-learn, tensorflow==2.22.0, mlflow==3.18.1,
matplotlib, seaborn, fastapi, uvicorn[standard], pydantic, joblib,
pytest, httpx, ruff, ipykernel, streamlit==1.68.0
```

## Instalación paso a paso

```bash
# 1. Entrar al proyecto
cd proyecto-ictus-grupo-Isbel-Brian

# 2. Crear el entorno virtual
python -m venv .venv

# 3. Activar el entorno virtual
# Linux / macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

# 4. Instalar dependencias
pip install -r requirements.txt

# 5. Colocar el CSV descargado en data/
# data/healthcare-dataset-stroke-data.csv
```

## Estructura del proyecto

```
.
├── .github/workflows/             # CI (Ruff + Pytest) y auditoría automática de PRs
├── api/app.py                     # API REST FastAPI (/health, /predict, /explain)
├── data/                          # CSV en local (ignorado por git)
├── modelos/                       # Artefactos del modelo (binarios ignorados; config.json y artefactos.zip versionados)
├── notebooks/01_eda_y_modelos.ipynb # EDA y experimentación
├── scripts/
│   ├── empaquetar_modelos.py      # Genera modelos/artefactos.zip para despliegue
│   └── evaluar_test.py            # Evaluación única final en test
├── src/
│   ├── explicabilidad.py          # SHAP global y por paciente
│   ├── preprocesado.py            # Pipeline de preprocesado (sin data leakage)
│   └── train.py                   # Baseline, red Keras, MLflow y validación cruzada
├── app_streamlit.py               # Dashboard interactivo
├── tests/                         # Suite de Pytest
├── Dockerfile                     # Imagen de la API y del dashboard
├── docker-compose.yml             # Ejecución local de API y Streamlit
├── render.yaml                    # Blueprint de despliegue en Render
├── .gitignore
├── pytest.ini
└── requirements.txt
```

## Uso

Todos los comandos se ejecutan desde la raíz del proyecto, con el entorno virtual activado y el CSV en `data/`.

### Entrenar

```bash
python -m src.train
```

Genera los experimentos en MLflow, selecciona el modelo ganador en validación y exporta los artefactos a `modelos/` (`preprocesador.joblib`, el modelo y `config.json` con el umbral).

### Ver los experimentos en MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Abre `http://localhost:5000` para comparar los runs del experimento `riesgo-ictus-f5`.

### Levantar la API

```bash
uvicorn api.app:app --reload
```

- `GET /health`: estado del servicio y de los artefactos cargados.
- `POST /predict`: recibe los datos clínicos de un paciente y devuelve la probabilidad y la predicción binaria usando el umbral de `modelos/config.json`.
- `POST /explain`: misma entrada que `/predict` y devuelve, además, los cinco factores que más influyen en el riesgo de ese paciente (SHAP). Requiere `modelos/X_fondo.joblib`.
- Documentación interactiva (Swagger): `http://localhost:8000/docs`.

### Explicabilidad (SHAP)

`python -m src.train` exporta `modelos/X_fondo.joblib` (muestra de train) y genera en `reports/` los gráficos `shap_summary.png` y `shap_beeswarm.png` con el modelo ganador y el conjunto de validación. El módulo `src/explicabilidad.py` elige el explainer adecuado (Linear, Tree o Kernel) y calcula la contribución de cada variable con su dirección.

### Dashboard

```bash
python -m streamlit run app_streamlit.py
```

### Tests y linter

```bash
pytest
ruff check .
```

## Modelo y resultados

- **Problema**: clasificación binaria (`stroke`), con fuerte desbalanceo (~5 % de positivos).
- **Métrica principal**: Recall de la clase 1 manteniendo una Precision razonable, además de F1 y AUC-ROC.
- **Selección**: modelo y umbral se eligen **solo en validación**. El conjunto de test se evalúa una única vez al final.
- **Modelo final**: `LogisticRegression` con `class_weight="balanced"`, umbral `0.40`.

## Evaluación Final en Test (Modelo Congelado)

Evaluación única ejecutada sobre la partición reservada `test` (15%) utilizando el modelo seleccionado en validación (`01_logreg_balanced_u040`, `LogisticRegression` con `class_weight="balanced"`) y el umbral fijo de decisión `0.40` (`modelos/config.json`).

| Conjunto | Umbral | AUC-ROC | Recall | Precision | F1-score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 0.40 | 0.8573 | — | — | — |
| Validación | 0.40 | 0.8017 | 0.8378 | 0.1040 | 0.1851 |
| Test (evaluación única) | 0.40 | 0.8222 | 0.8108 | 0.1158 | 0.2027 |

### Análisis de generalización (`train` vs `test`)
- **Estabilidad del AUC-ROC:** La diferencia entre `train` (`0.8573`) y `test` (`0.8222`) es de `0.0351` puntos (inferior al umbral de 5 puntos porcentuales), confirmando buena generalización sin sobreajuste.
- **Equilibrio Recall vs Precision:** El umbral `0.40` prioriza detectar casos positivos reales de ictus (`test_recall = 0.8108`, ~81% de sensibilidad), asumiendo una precisión baja (`0.1158`) derivada del fuerte desbalanceo natural de la clase positiva (~5%) y del tamaño reducido del conjunto `test`.

### Ejecución reproducible

```bash
python scripts/evaluar_test.py
```

El script carga `modelos/config.json`, `modelos/preprocesador.joblib` y el modelo indicado en `config.json`, reproduce la partición `test` con `src.preprocesado.cargar_datos` y `dividir_datos`, y aplica una única vez el umbral congelado `0.40` sin reajustar ni modificar el modelo ni el umbral.

## Despliegue en Render

El despliegue se define con el Blueprint `render.yaml`:

- **ictus-api**: la API FastAPI, con health check en `/health`.
- **ictus-streamlit**: el dashboard (`app_streamlit.py`), en un segundo servicio.

Los binarios del modelo no se versionan (`modelos/*.joblib` está en `.gitignore`), pero el despliegue necesita `config.json`, `preprocesador.joblib`, el modelo y `X_fondo.joblib`. Por eso se guarda un paquete pequeño, `modelos/artefactos.zip` (unos 8 KB), que se genera con:

```bash
python scripts/empaquetar_modelos.py
```

El `Dockerfile` descomprime ese ZIP en `modelos/` durante el build. También acepta la variable de build `MODELOS_URL` con la URL pública de otro ZIP, que tiene prioridad si está definida.

> **Notas de despliegue:** `MODELOS_URL` debe ser una URL limpia, sin rutas duplicadas ni segmentos repetidos. Si configuras un **Docker Command** en el panel de Render, este sobrescribe el `dockerCommand` de `render.yaml` y el `CMD` del `Dockerfile`.

Pasos:

1. En Render, *New* → *Blueprint*, conectar este repositorio y elegir la rama.
2. Render lee `render.yaml`, construye la imagen con el ZIP incluido y crea los servicios. El despliegue es automático en cada push a esa rama (`autoDeploy: true`).
3. Comprobar el health check: `GET https://<servicio>.onrender.com/health`.

El contenedor escucha en `$PORT`, que Render inyecta.

> En el plan gratuito el servicio se suspende tras un periodo de inactividad y tarda en despertar.

## Flujo de trabajo

- `main`: versión estable. Solo recibe Pull Requests revisados.
- `dev`: rama de integración.
- Ramas de tarea (`feature/*`, `fix/*`, `docs/*`) creadas desde `dev`.

Cada tarea se abre como Pull Request hacia `dev`, con revisión de otro integrante y commits en formato Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`). Los PR llevan una auditoría automática (GitHub Actions) que comprueba archivos prohibidos, posible data leakage, linter y tests.
