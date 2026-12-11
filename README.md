## Evaluación Final en Test (Modelo Congelado)

Evaluación única ejecutada sobre la partición reservada `test` (15%) utilizando el modelo seleccionado en validación (`01_logreg_balanced_u040`, `LogisticRegression` con `class_weight="balanced"`) y el umbral fijo de decisión `0.40` (`modelos/config.json`).

| Conjunto | Umbral | AUC-ROC | Recall | Precision | F1-score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 0.40 | 0.8573 | — | — | — |
| **Validación** | 0.40 | 0.8017 | 0.8378 | 0.1040 | 0.1851 |
| **Test (evaluación única)** | 0.40 | **0.8222** | **0.8108** | **0.1158** | **0.2027** |

### Análisis de generalización (`train` vs `test`)
- **Estabilidad del AUC-ROC:** La diferencia entre `train` (`0.8573`) y `test` (`0.8222`) es de `0.0351` puntos (inferior al umbral de 5 puntos porcentuales), confirmando buena generalización sin sobreajuste.
- **Equilibrio Recall vs Precision:** El umbral `0.40` prioriza detectar casos positivos reales de ictus (`test_recall = 0.8108`, ~81% de sensibilidad), asumiendo una precisión baja (`0.1158`) derivada del fuerte desbalanceo natural de la clase positiva (~5%) y del tamaño reducido del conjunto `test`.

### Ejecución reproducible

```bash
python scripts/evaluar_test.py
```

El script carga `modelos/config.json`, `modelos/preprocesador.joblib` y el modelo indicado en `config.json`, reproduce la partición `test` con `src.preprocesado.cargar_datos` y `dividir_datos`, y aplica una única vez el umbral congelado `0.40` sin reajustar ni modificar el modelo ni el umbral.
