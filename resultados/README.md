# `resultados` — salidas del modelo

Aquí están las métricas, predicciones y manifiestos. **No hay datos de
entrenamiento**; el dataset limpio está en
[`../data/processed/enaho_2023_hogares.csv`](../data/processed/enaho_2023_hogares.csv).

## Estructura

```text
resultados/
├── metricas/
│   ├── auditoria_limpieza.csv       # controles de filas, target, outliers
│   ├── faltantes_por_columna.csv    # % de faltantes por variable
│   ├── atipicos_criterios.csv       # criterios, límites y conteos
│   ├── balance_split.csv           # hogares por dominio y split
│   ├── ajuste_hiperparametros.csv   # todas las configuraciones evaluadas
│   ├── comparacion_modelos.csv      # los cinco modelos en CV out-of-fold
│   ├── evaluacion_prueba.csv        # los cinco modelos + línea base en prueba
│   ├── sensibilidad.csv             # sin ingreso, sin outliers, < S/ 50, ponderado, smearing
│   ├── importancia_variables.csv    # permutación
│   ├── errores_dominio.csv          # RMSE/R² por dominio
│   ├── errores_quintil.csv          # RMSE/R² por quintil de ingreso
│   ├── calibracion_deciles.csv      # promedio real vs predicho por decil
│   ├── escalamiento.csv             # tiempo de ajuste vs tamaño de muestra
│   ├── estabilidad_groupshuffle.csv # 10 reparticiones × 5 modelos
│   ├── estabilidad_groupshuffle_resumen.csv # media, sd y victorias
│   └── archivo/
│       ├── prueba_capas_mlp.csv     # diagnóstico de profundidad del MLP
│       └── impacto_quitar_variables.csv # aumento de RMSE al quitar variables
├── predicciones/
│   ├── predicciones_prueba.csv      # 6 766 hogares × 5 modelos
│   └── casos_prueba.csv             # 8 casos individuales
└── manifiestos/
    ├── split_manifest.json          # semilla, tamaños, auditoría y hash
    └── modelo_manifiesto.json       # ganador, parámetros, métricas, hash
```

## Archivos

| Archivo | Filas | Contenido | Uso |
|---|---:|---|---|
| `metricas/auditoria_limpieza.csv` | 21 | Filas, duplicados, target, faltantes y outliers | Auditoría |
| `metricas/faltantes_por_columna.csv` | 55 | Porcentaje de faltantes por variable | Limpieza |
| `metricas/atipicos_criterios.csv` | 5 | Criterios, límites y conteos de atípicos | Auditoría |
| `metricas/balance_split.csv` | 9 | Hogares por dominio y partición | Split |
| `metricas/ajuste_hiperparametros.csv` | 63 | RMSE CV y train de cada configuración evaluada | Evidencia de tuning |
| `metricas/comparacion_modelos.csv` | 5 | RMSE/R² de CV, métricas out-of-fold, parámetros, tiempos y pliegues ganados | Comparación |
| `metricas/evaluacion_prueba.csv` | 6 | MSE/RMSE/MAE/R², intervalos bootstrap y métricas en soles | Evaluación final |
| `metricas/sensibilidad.csv` | 6 | Principal, sin ingreso, sin outliers IQR, sin gasto < S/ 50, ponderado y smearing | Robustez |
| `metricas/importancia_variables.csv` | 43 | Importancia por permutación | Interpretación |
| `metricas/errores_dominio.csv` | 8 | RMSE/R² por dominio | Errores |
| `metricas/errores_quintil.csv` | 5 | RMSE/R² por quintil de ingreso | Errores |
| `metricas/calibracion_deciles.csv` | 10 | Promedio real vs predicho por decil | Diagnóstico auxiliar |
| `metricas/escalamiento.csv` | 25 | Tiempo de ajuste y predicción por tamaño | Costo |
| `metricas/estabilidad_groupshuffle.csv` | 50 | RMSE de 5 modelos en 10 reparticiones | Estabilidad |
| `metricas/estabilidad_groupshuffle_resumen.csv` | 5 | Media, sd, victorias y ranking | Estabilidad |
| `metricas/archivo/prueba_capas_mlp.csv` | 7 | RMSE CV de arquitecturas de 1 a 4 capas ocultas | Diagnóstico (no final) |
| `metricas/archivo/impacto_quitar_variables.csv` | 6 | Aumento de RMSE al quitar variables | Respaldo |
| `predicciones/predicciones_prueba.csv` | 6 766 | Predicción de los cinco modelos por hogar de prueba | Predicciones |
| `predicciones/casos_prueba.csv` | 8 | Ocho hogares con error porcentual de cada modelo | Casos individuales |
| `manifiestos/split_manifest.json` | — | Semilla 42, tamaños, auditoría y hash | Reproducibilidad |
| `manifiestos/modelo_manifiesto.json` | — | Ganador, hiperparámetros, métricas, tiempos, hash y versiones | Reproducibilidad |

## Cómo se regeneran

```bash
python scripts/02_construir_dataset.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_desarrollo.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_estabilidad.ipynb
python scripts/03_generar_resultados.py
```

El notebook produce las métricas, las predicciones, el manifiesto del modelo y
la figura de 60 hogares. El script 03 vuelve a generar esa figura y los casos
individuales **a partir de las predicciones guardadas**; no reentrena modelos.

El diagnóstico `metricas/archivo/prueba_capas_mlp.csv` compara arquitecturas de
1 a 4 capas ocultas usando solo entrenamiento y validación cruzada. **No
reevalúa la prueba ni cambia el modelo final**; sirve para responder si una red
más profunda mejora el resultado. La figura correspondiente está en
`notebooks/figuras/archivo/prueba_capas_mlp.png`.
