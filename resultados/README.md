# `resultados` — salidas del modelo

Aquí están las métricas, predicciones y manifiestos. **No hay datos de
entrenamiento**; el dataset limpio está en
[`../data/processed/enaho_2023_hogares.csv`](../data/processed/enaho_2023_hogares.csv).

## Estructura

```text
resultados/
├── metricas/
│   ├── comparacion_modelos.csv      # los cinco modelos en validación
│   ├── evaluacion_prueba.csv        # SVMR y línea base en prueba
│   ├── sensibilidad_sin_ingreso.csv # con y sin log_ingreso_pc
│   └── importancia_variables.csv    # permutación
├── predicciones/
│   ├── predicciones_prueba.csv      # 5 091 hogares × 5 modelos
│   └── casos_prueba.csv             # 8 casos individuales
└── manifiestos/
    ├── split_manifest.json          # semilla y tamaños de la partición
    └── modelo_manifiesto.json       # ganador, parámetros, métricas, hash
```

## Archivos

| Archivo | Filas | Contenido | Uso |
|---|---:|---|---|
| `metricas/comparacion_modelos.csv` | 5 | RMSE de CV, MSE/RMSE/MAE/R² de validación, hiperparámetros y tiempo por modelo | Comparación de modelos |
| `metricas/evaluacion_prueba.csv` | 2 | Métricas finales de SVMR y línea base en prueba | Evaluación final |
| `metricas/sensibilidad_sin_ingreso.csv` | 2 | RMSE y R² con y sin `log_ingreso_pc` | Robustez sin ingreso |
| `metricas/importancia_variables.csv` | 43 | Importancia por permutación | Respaldo técnico |
| `predicciones/predicciones_prueba.csv` | 5 091 | Predicción de los cinco modelos por hogar de prueba | Predicciones de prueba |
| `predicciones/casos_prueba.csv` | 8 | Ocho hogares con error porcentual de cada modelo | Casos individuales |
| `manifiestos/split_manifest.json` | — | Semilla 42 y tamaños de la partición | Reproducibilidad |
| `manifiestos/modelo_manifiesto.json` | — | Ganador, hiperparámetros, métricas, tiempos, hash y versiones | Reproducibilidad |

## Cómo se regeneran

```bash
python scripts/02_construir_dataset.py
python scripts/03_generar_resultados.py
```

El notebook `notebooks/01_desarrollo.ipynb` produce las métricas y el manifiesto
del modelo; el script 03 produce las predicciones y los casos.
