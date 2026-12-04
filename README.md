# Gasto de los hogares: ENAHO 2023

Este proyecto estima el **gasto total mensual per cápita de los hogares
peruanos** a partir de sus características sociodemográficas, educativas,
laborales, de vivienda y de ingreso. La unidad de análisis es el **hogar** y el
problema es de **regresión**, no de clasificación.

El estudio usa la **Encuesta Nacional de Hogares (ENAHO) 2023**, metodología
actualizada, publicada por el Instituto Nacional de Estadística e Informática
(INEI). La base final tiene **33 886 hogares** y **5 359 conglomerados**.

## Objetivo y variable objetivo

El target es el logaritmo del gasto total mensual per cápita:

$$
\text{log\_gasto\_pc} = \log\left(\frac{\text{GASHOG2D}}{12 \times \text{MIEPERHO}}\right)
$$

donde `GASHOG2D` es el gasto total bruto anual del hogar y `MIEPERHO` el número
de miembros. El logaritmo reduce la asimetría del gasto (de 3,08 a 0,10) y hace
que el RMSE se lea como un error relativo aproximado.

No se usan componentes del gasto, `POBREZA` ni `ESTRSOCIAL` como predictores:
son derivados del gasto o de un índice socioeconómico compuesto y producirían
fuga de información.

## Datos

**Data final:** [`data/processed/enaho_2023_hogares.csv`](data/processed/enaho_2023_hogares.csv)
— 33 886 hogares × 55 columnas. Es la única tabla que se usa para entrenar.
En `data/` no hay métricas ni predicciones: todo eso está en
[`resultados/`](resultados/README.md).

| Archivo | Contenido |
|---|---|
| [`data/README.md`](data/README.md) | Mapa de `data/`: solo dataset inicial y dataset limpio |
| [`data/processed/enaho_2023_hogares.csv`](data/processed/enaho_2023_hogares.csv) | Base de modelado: 33 886 hogares × 55 columnas |
| [`documentacion/diccionario_variables.csv`](documentacion/diccionario_variables.csv) | Diccionario de las variables construidas |
| [`documentacion/limpieza_datos.md`](documentacion/limpieza_datos.md) | Auditoría: filas conservadas, duplicados, faltantes, outliers y partición |
| [`documentacion/origen_datos.md`](documentacion/origen_datos.md) | Fuente, módulos, llaves y transformaciones |
| [`resultados/README.md`](resultados/README.md) | Índice de métricas, predicciones y manifiestos del modelo |

La base se construye con cuatro módulos de ENAHO 2023:

| Módulo | Contenido | Uso |
|---|---|---|
| 34 | Sumaria: variables calculadas por hogar | Target, ingreso, tamaño y diseño muestral |
| 01 | Vivienda y servicios | Materiales, agua, saneamiento, electricidad, activos y NBI |
| 02 | Características de los miembros | Edad, sexo, parentesco, estado civil y jefatura |
| 05 | Empleo e ingresos (personas de 14+) | Educación del jefe, ocupación y número de ocupados |

Las variables originales se descargan y descomprimen con
[`scripts/01_descargar_enaho.py`](scripts/01_descargar_enaho.py) y la base se
construye con [`scripts/02_construir_dataset.py`](scripts/02_construir_dataset.py).

## Protocolo

| Elemento | Decisión |
|---|---|
| Población | Hogares ENAHO 2023 con gasto positivo, al menos un miembro e ingreso positivo |
| Predictores | Composición, jefe, educación, empleo, vivienda, servicios, dominio, departamento, mes y log del ingreso per cápita |
| Separación | 70 % desarrollo, 15 % validación y 15 % prueba, **por conglomerado** y estratificada por dominio; semilla 42 |
| Validación interna | `GroupKFold` de 3 pliegues por conglomerado, solo en desarrollo |
| Métrica principal | RMSE en la escala logarítmica |
| Desempate | MAE en validación |
| Línea base | Mediana del target en desarrollo |
| Prueba | Una sola evaluación, después de fijar el modelo |
| Alcance | Asociación predictiva, no causalidad |

La separación por conglomerado evita que hogares vecinos —entrevistados por el
mismo encuestador— queden repartidos entre desarrollo y prueba.

## Modelos comparados

Se comparan los cinco modelos de la rúbrica con el mismo conjunto de variables,
la misma separación y la misma métrica:

1. Regresión Lineal (OLS).
2. KNNR (`KNeighborsRegressor`), con ponderación por distancia.
3. ANNR (`MLPRegressor`), red neuronal de perceptrones multicapa.
4. DTR (`DecisionTreeRegressor`).
5. SVMR (`SVR` con kernel RBF).

Los hiperparámetros se ajustan solo con desarrollo. KNNR y SVMR usan búsqueda
exhaustiva; ANNR y DTR, búsqueda aleatoria. La validación solo compara los modelos
ya ajustados.

| Modelo | MSE validación | RMSE validación | MAE validación | R² validación |
|---|---:|---:|---:|---:|
| **SVMR** | **0,1114** | **0,3338** | **0,2566** | **0,7682** |
| ANNR | 0,1131 | 0,3364 | 0,2592 | 0,7646 |
| Regresión Lineal | 0,1159 | 0,3405 | 0,2630 | 0,7587 |
| DTR | 0,1341 | 0,3662 | 0,2812 | 0,7209 |
| KNNR | 0,1559 | 0,3948 | 0,3103 | 0,6757 |
| Línea base (media) | 0,4811 | 0,6936 | 0,5538 | −0,0010 |

El ganador es **SVMR** con `C=0,5`, `epsilon=0,2` y `gamma='scale'`. La ANNR
queda segunda con dos capas ocultas (64 y 32), activación `tanh`, `alpha=1e-4`,
`learning_rate_init=0,003` y `batch_size=256`. La diferencia entre ambos es de
solo 0,0026 de RMSE: la mejora es real pero modesta.

| Modelo | Mejor configuración |
|---|---|
| Regresión Lineal | Sin hiperparámetros |
| KNNR | `n_neighbors=30`, `weights='distance'`, `p=2` |
| ANNR | capas `(64, 32)`, `tanh`, `alpha=1e-4`, `lr=0,003`, `batch_size=256` |
| DTR | `max_depth=10`, `min_samples_leaf=100`, `max_features=0,7` |
| SVMR | `C=0,5`, `epsilon=0,2`, `gamma='scale'` |

## Estructuras de datos y costo

| Modelo | Estructura principal | Costo de entrenamiento | Costo de predicción |
|---|---|---|---|
| Regresión Lineal | Matriz \(X\) y coeficientes (QR/SVD) | \(O(np^2)\) | \(O(p)\) |
| KNNR | KD-tree/BallTree; con 158 columnas cae a fuerza bruta | \(O(np)\) | \(O(np)\) |
| ANNR | Matrices de pesos y retropropagación | \(O(\text{épocas} \cdot n \cdot \text{parámetros})\) | \(O(\text{parámetros})\) |
| DTR | Árbol binario de decisión | \(O(np \log n)\) | \(O(\text{profundidad})\) |
| SVMR | Matriz de kernel y vectores de soporte | \(O(n^2)\) a \(O(n^3)\) | \(O(n_{sv} \cdot p)\) |

La matriz de diseño queda en **23 715 × 158** después del one-hot. KNNR elige
fuerza bruta (`_fit_method='brute'`), no KD-tree, porque en 158 dimensiones el
árbol pierde ventaja. El DTR queda con profundidad 10 y 173 hojas. El SVMR usa
**12 137 vectores de soporte** en desarrollo y **14 636** al reentrenar con
desarrollo + validación.

Tiempos medidos en un reajuste sobre desarrollo y predicción sobre validación:

| Modelo | Ajuste (s) | Predicción (s) |
|---|---:|---:|
| Regresión Lineal | 0,25 | 0,028 |
| KNNR | 0,10 | 0,218 |
| ANNR | 4,16 | 0,035 |
| DTR | 0,26 | 0,013 |
| SVMR | 20,24 | 5,325 |

El ajuste final del SVMR con 28 795 hogares tarda unos **30 s** y la predicción de
los 5 091 hogares de prueba, **7 s**. Es el precio de su mejor RMSE.

## Resultado final en prueba

El modelo se reentrena con desarrollo + validación (28 795 hogares) y se evalúa
una sola vez en los 5 091 hogares de prueba.

| Métrica | Modelo | Línea base |
|---|---:|---:|
| MSE en log | **0,1083** | 0,4602 |
| RMSE en log | **0,3291** | 0,6784 |
| MAE en log | **0,2525** | 0,5388 |
| R² en log | **0,7645** | −0,0007 |
| MAE en soles por persona-mes | **S/ 203** | S/ 431 |
| RMSE en soles por persona-mes | **S/ 336** | S/ 710 |
| Error relativo mediano | **19,4 %** | 43,4 % |
| RMSE ponderado por `FACTOR07` | **0,3358** | 0,6702 |

El modelo reduce el RMSE de la línea base en **51,5 %**. Las métricas ponderadas
son casi idénticas a las no ponderadas, así que el resultado no depende de unos
pocos hogares con peso alto.

**Sensibilidad sin ingreso.** Al quitar `log_ingreso_pc`, el RMSE de prueba sube
de 0,3291 a 0,4148 y el R² baja de 0,7645 a 0,6259. El ingreso es el predictor
dominante, pero las características estructurales solas siguen explicando el
63 % de la varianza.

## Estructura del proyecto

```
proyecto-enaho-gasto/
├── data/                        # SOLO datasets
│   ├── README.md                # mapa de data inicial y data limpia
│   ├── raw/                     # 4 zips originales del INEI (no versionados)
│   └── processed/
│       └── enaho_2023_hogares.csv   # dataset limpio
├── resultados/                  # métricas, predicciones y manifiestos
│   ├── README.md
│   ├── metricas/
│   ├── predicciones/
│   └── manifiestos/
├── documentacion/
│   ├── README.md
│   ├── diccionario_variables.csv
│   ├── origen_datos.md          # fuente, llaves y transformaciones
│   └── limpieza_datos.md        # auditoría de filas, faltantes, outliers y split
├── notebooks/
│   ├── 01_desarrollo.ipynb      # notebook ejecutado (único)
│   └── figuras/                 # figuras del análisis
│       └── archivo/             # figuras de EDA y versiones anteriores
├── scripts/
│   ├── 01_descargar_enaho.py    # descarga y descomprime los módulos
│   ├── 02_construir_dataset.py  # construye la base y el split fijo
│   └── 03_generar_resultados.py # predicciones, casos y figuras
├── requirements.txt
└── README.md
```

## Figuras del análisis

| Archivo | Contenido |
|---|---|
| `figuras/distribucion_gasto.png` | Distribución del gasto y del logaritmo |
| `figuras/correlaciones.png` | Matriz de correlación de las principales variables numéricas |
| `figuras/comparacion_modelos.png` | RMSE de validación de los cinco modelos |
| `figuras/real_vs_predicho_prueba.png` | Los cinco modelos sobre los mismos 60 hogares + RMSE en los 5 091 hogares de prueba |

En `figuras/archivo/` quedan las figuras de EDA y las versiones anteriores que
no se usan en el análisis principal. Se conservan para trazabilidad; el notebook
las vuelve a generar allí si se ejecuta completo.

El notebook también incluye una tabla con el método de búsqueda, el número de
combinaciones y la mejor configuración de hiperparámetros de cada modelo.

## Reproducción

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Descargar y descomprimir los módulos de ENAHO 2023
python scripts/01_descargar_enaho.py

# 2. Construir la base de hogares y la separación fija
python scripts/02_construir_dataset.py

# 3. Ejecutar el notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/01_desarrollo.ipynb

# 4. Generar predicciones, casos y figuras
#    (salidas en resultados/metricas y resultados/predicciones)
python scripts/03_generar_resultados.py
```

La semilla es **42** y la partición queda guardada en la base; el notebook no
vuelve a sortearla. Las figuras del análisis quedan en `notebooks/figuras/` y
las de EDA o versiones anteriores en `notebooks/figuras/archivo/`.

## Limitaciones

1. **Corte transversal.** Se usa solo 2023: el modelo describe asociaciones de
   ese año, no cambios en el tiempo ni causalidad.
2. **Ingreso y gasto simultáneos.** El ingreso es el predictor más fuerte, pero
   ambos se determinan conjuntamente y se miden con error. La sensibilidad sin
   ingreso no resuelve la endogeneidad.
3. **Muestreo complejo.** Los modelos se entrenan sin ponderar. Las métricas
   ponderadas por `FACTOR07` se reportan como robustez, pero no se calculan
   errores estándar de diseño.
4. **Faltantes estructurales.** `dependencia` y `tasa_ocupacion` no están
   definidas en 12,5 % de los hogares (sin personas de 15 a 64). Se imputan con
   la mediana y se añade el indicador `sin_15_64`.
5. **Outliers.** No se recorta el target: los hogares de gasto muy alto son
   plausibles y recortarlos sesgaría la cola. El logaritmo reduce su influencia,
   pero el MAE en soles sigue siendo sensible a ellos.
6. **Geografía agregada.** Se usa dominio y departamento; no se explota la
   variación distrital ni el panel de ENAHO.
7. **Prueba única.** El resultado es una estimación con incertidumbre muestral;
   no se reportan intervalos de confianza.

## Resultados por segmento

El error es menor en Costa Norte (RMSE 0,286) y Costa Centro (0,289), y mayor en
Sierra Norte (0,357), Sierra Sur (0,349) y Sierra Centro (0,342). Por quintil de
ingreso, el RMSE más alto aparece en Q1 (0,351) y el R² más bajo en Q2 (0,250) y
Q3 (0,275). Esas diferencias son la principal línea de mejora, por ejemplo con
modelos por dominio o variables locales.

## Prueba reproducible

El código, los datos y los resultados están en:

<https://github.com/Ismaelsalvador18/Proyecto-ENAHO-gasto>
