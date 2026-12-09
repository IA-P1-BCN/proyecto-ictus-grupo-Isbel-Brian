# Contexto del Proyecto: Prediccion de Riesgo de Ictus (Hospital F5)

## Reglas de Negocio y Evaluacion
- Clasificacion binaria sobre Stroke Dataset (~5% clase positiva).
- Metrica principal: Recall de la clase 1 manteniendo una Precision razonable, ademas de F1 y AUC-ROC.
- El conjunto de test se evalua una sola vez al final. La seleccion de modelo y umbral se hace exclusivamente en validacion.
- Si la diferencia entre train y test supera 5 puntos, se explica en el informe; nunca se reajusta mirando test.

## Estructura y Convenciones
- src/preprocesado.py: Pipeline reproducible (imputacion bmi, OneHotEncoder, StandardScaler) ajustado solo con train.
- src/train.py: Entrena baseline (scikit-learn) y red neuronal (Keras con Dropout y EarlyStopping), registra >=5 experimentos en MLflow y guarda en modelos/ (modelo, preprocesador y config JSON con umbral y columnas).
- api/app.py: FastAPI con /health y /predict usando los artefactos de modelos/.
- Codigo Python modular, limpio, sin comentarios innecesarios y con manejo de errores.
