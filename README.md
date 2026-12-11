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
| [`documentacion/diccionario_variables.csv`](documentacion/diccionario_variables.csv) | Diccionario de las 55 variables |
| [`documentacion/limpieza_datos.md`](documentacion/limpieza_datos.md) | Auditoría: filas, duplicados, faltantes, outliers y partición |
| [`documentacion/origen_datos.md`](documentacion/origen_datos.md) | Fuente, módulos, llaves y transformaciones |
| [`resultados/README.md`](resultados/README.md) | Índice de métricas, predicciones y manifiestos |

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
| Separación | **80 % entrenamiento / 20 % prueba** por **conglomerado** (`CONGLOME`), estratificada por **dominio**; no se divide por hogar ni por departamento; semilla 42 |
| Validación interna | `GroupKFold` de **5 pliegues** por conglomerado, solo en entrenamiento |
| Métrica principal | RMSE en la escala logarítmica |
| Desempate | MAE |
| Línea base | Mediana del target en entrenamiento |
| Prueba | Una sola evaluación, después de fijar el modelo |
| Alcance | Asociación predictiva, no causalidad |

La separación se hace por **conglomerado** (`CONGLOME`), no por hogar ni por
departamento: todos los hogares de un conglomerado caen en el mismo lado. El
**dominio** solo se usa para estratificar. Así se evita que hogares vecinos
—entrevistados por el mismo encuestador— queden repartidos entre entrenamiento y
prueba. La comparación de modelos se hace con predicciones **out-of-fold** dentro del 80 %
de entrenamiento; la prueba no participa en ninguna decisión. No se usa un tercer
grupo de validación porque repetiría la comparación de la validación cruzada y
reduciría los datos disponibles para ajustar.

### Atípicos: criterio explícito

No hay un “atípico absoluto”: se declara un criterio y se prueba su sensibilidad.
El criterio principal es **IQR 1,5 en `log_gasto_pc`**, porque es la escala que se
modela y porque detecta las dos colas. Los chequeos complementarios son el IQR en
soles, los percentiles 0,5/99,5 y las banderas de gasto < S/ 50 y < S/ 100.

| Criterio | Casos | Decisión |
|---|---:|---|
| IQR 1,5 en `log_gasto_pc` | 264 (81 bajos, 183 altos) | Se conservan; sensibilidad |
| IQR 1,5 en `gasto_pc_mes` | 1 927 (cola alta) | Se conservan |
| Percentiles 0,5 y 99,5 | 340 | Chequeo no paramétrico |
| Gasto per cápita < S/ 50 | 4 | Bandera de revisión |
| Gasto per cápita < S/ 100 | 63 | Bandera de revisión |

**Ningún hogar se elimina.** El caso más bajo es el hogar `009121-259-11`
(Sierra Sur, Puno, 2 miembros): S/ 813,53 de gasto anual, S/ 67,79 mensuales y
**S/ 33,90 per cápita**, con ingreso per cápita de S/ 291,44. No es un problema de
tamaño del hogar —el gasto per cápita ya divide entre miembros— y queda marcado
por el criterio IQR. Se conserva para no sesgar la distribución y se reporta la
sensibilidad sin outliers.

## Modelos comparados

Se comparan los cinco modelos de la rúbrica con el mismo conjunto de variables,
la misma partición y la misma métrica:

1. Regresión Lineal Múltiple (OLS).
2. KNN (`KNeighborsRegressor`), con ponderación por distancia.
3. MLP (`MLPRegressor`), red neuronal de perceptrones multicapa.
4. Árbol de Decisión (`DecisionTreeRegressor`) para regresión.
5. SVR (`SVR` con kernel RBF), máquina de vectores de soporte para regresión.

Los hiperparámetros se ajustan solo con entrenamiento, con `GroupKFold(5)`. Las
rejillas se diseñaron para poder graficar la curva de cada parámetro: no se
prueban combinaciones al azar. La comparación usa las mismas cinco particiones
para todos los modelos.

### Comparación en validación cruzada (out-of-fold)

| Modelo | MSE | RMSE | MAE | R² | Pliegues ganados |
|---|---:|---:|---:|---:|---:|
| **MLP** | **0,1131** | **0,3363** | **0,2588** | **0,7575** | **4 de 5** |
| SVR | 0,1135 | 0,3369 | 0,2594 | 0,7566 | 1 de 5 |
| Regresión Lineal | 0,1160 | 0,3407 | 0,2621 | 0,7512 | 0 |
| Árbol de Decisión | 0,1362 | 0,3690 | 0,2832 | 0,7081 | 0 |
| KNN | 0,1574 | 0,3967 | 0,3119 | 0,6626 | 0 |

El **MLP** gana la validación cruzada con **0,3363** de RMSE, pero el **SVR**
queda a solo **0,0006**: son dos modelos estadísticamente indistinguibles. El
MLP gana 4 de 5 pliegues y es más barato de entrenar; el SVR gana 1 pliegue y
queda primero en la prueba por un margen aún menor.

### Mejor configuración

| Modelo | Configuración elegida |
|---|---|
| Regresión Lineal | Sin hiperparámetros |
| KNN | `n_neighbors=20`, `weights='distance'`, `p=2` |
| MLP | capas `(128, 64)`, `tanh`, `alpha=1e-3`, `lr=3e-3`, `batch_size=256`, early stopping |
| Árbol de Decisión | `max_depth=12`, `min_samples_leaf=50`, `max_features=0,7` |
| SVR | `C=0,5`, `epsilon=0,2`, `gamma='scale'` |

### Diagnóstico de profundidad del MLP

La rejilla principal cubrió arquitecturas de 1 y 2 capas ocultas. Como chequeo
adicional se probaron 3 y 4 capas con la misma CV de 5 pliegues y los mismos
hiperparámetros. La mejor variante de 4 capas, `(128, 64, 32, 16)`, obtiene
**0,335554** frente a **0,336295** del modelo registrado `(128, 64)`: una mejora
de **0,00074**, menor que la desviación entre pliegues (≈0,003).

El modelo final no cambia: sigue siendo el MLP de **2 capas ocultas** elegido en
la rejilla pre-registrada, con **28 673 parámetros** y **36 épocas**. La prueba
no se reutilizó para evaluar las variantes más profundas. La figura y la tabla
del diagnóstico están en:

- `notebooks/figuras/archivo/prueba_capas_mlp.png`
- `resultados/metricas/archivo/prueba_capas_mlp.csv`

## Resultado final en prueba

Los cinco modelos se reentrenan con los 27 120 hogares de entrenamiento y se
evalúan una sola vez en los **6 766 hogares de prueba**. La decisión ya estaba
fijada con la validación cruzada.

| Modelo | MSE | RMSE | MAE | R² | MAE en soles | Error relativo mediano |
|---|---:|---:|---:|---:|---:|---:|
| **MLP** | **0,1101** | **0,3318** | **0,2542** | **0,7684** | **S/ 207** | **19,9 %** |
| SVR | 0,1095 | 0,3309 | 0,2538 | 0,7697 | S/ 207 | 19,6 % |
| Regresión Lineal | 0,1121 | 0,3348 | 0,2583 | 0,7642 | S/ 212 | 20,2 % |
| Árbol de Decisión | 0,1321 | 0,3634 | 0,2805 | 0,7222 | S/ 231 | 22,2 % |
| KNN | 0,1572 | 0,3965 | 0,3112 | 0,6693 | S/ 256 | 24,9 % |
| Línea base (mediana) | 0,4757 | 0,6897 | 0,5504 | −0,0007 | S/ 441 | 44,1 % |

El modelo reduce el RMSE de la línea base en **52 %**. El intervalo bootstrap al
95 % del RMSE del MLP es [0,3245; 0,3392]; el del SVR, [0,3235; 0,3379]. Las
métricas ponderadas por `FACTOR07` son casi idénticas (RMSE 0,3377 para MLP y
0,3362 para SVR), así que el resultado no depende de unos pocos hogares con peso
alto.

**Lectura honesta.** El MLP gana la validación cruzada por 0,0006 y el SVR gana
la prueba por 0,0009. La diferencia es mucho menor que la variación entre
pliegues; no se puede afirmar que uno sea claramente superior. La selección se
hizo con validación cruzada, antes de mirar la prueba. Si se prioriza el costo, el
MLP es más barato; si se prioriza el mínimo error en prueba, el SVR.

**Estabilidad del orden.** La brecha de 0,0006 en la CV es menor que la
variabilidad entre pliegues, así que no alcanza para declarar un ganador
absoluto. El anexo `notebooks/03_estabilidad.ipynb` repite 10 particiones
80/20 por conglomerado con los hiperparámetros fijos: **SVR gana 10/10**,
OLS queda segundo y MLP tercero. La prueba también favorece a SVR por
0,0009. Por robustez, el modelo recomendado para producción es **SVR**;
el notebook principal conserva la lectura clásica de la CV.

## Sensibilidad

| Variante | RMSE en log | R² | MAE en soles |
|---|---:|---:|---:|
| Principal (MLP) | 0,3318 | 0,7684 | S/ 207 |
| Sin `log_ingreso_pc` | 0,4190 | 0,6307 | S/ 270 |
| Sin outliers IQR del log | 0,3312 | 0,7692 | S/ 209 |
| Sin gasto per cápita < S/ 50 | 0,3319 | 0,7683 | S/ 208 |
| Ponderado por `FACTOR07` | 0,3377 | 0,7444 | — |
| Retransformación con smearing | 0,3318 | 0,7684 | S/ 208 |

Sin ingreso, el R² baja de 0,768 a 0,631: el ingreso es el predictor dominante,
pero las características estructurales solas siguen explicando una parte
importante. Excluir los outliers IQR del log mejora el RMSE en 0,0006 (0,3312
frente a 0,3318); excluir los casos con gasto < S/ 50 lo deja en 0,3319. La
mejora es marginal, menor que la desviación entre pliegues, y no compensa el
sesgo de eliminar hogares por el valor del target. Eso respalda conservarlos como
banderas de revisión.

## Errores por segmento

El error es menor en Costa Centro (RMSE 0,267) y Costa Norte (0,294), y mayor en
Sierra Centro (0,370), Sierra Sur (0,349) y Sierra Norte (0,345). Por quintil de
ingreso, el RMSE más alto aparece en Q1 (0,350) y el R² más bajo en Q2 y Q3
(0,244); en Q5 sube a 0,544. La calibración por deciles (diagnóstico auxiliar) sigue la diagonal, con una
ligera subestimación en la cola alta. Esas diferencias son la principal línea de
mejora, por ejemplo con modelos por dominio o variables locales.

## Estructuras de datos y costo

| Modelo | Estructura principal | Costo de entrenamiento | Costo de predicción |
|---|---|---|---|
| Regresión Lineal | Matriz \(X\) y coeficientes (QR/SVD) | \(O(np^2)\) | \(O(p)\) |
| KNN | KD-tree/BallTree; con 158 columnas cae a fuerza bruta | \(O(np)\) | \(O(np)\) |
| MLP | Matrices de pesos y retropropagación | \(O(\text{épocas} \cdot n \cdot \text{parámetros})\) | \(O(\text{parámetros})\) |
| Árbol de Decisión | Árbol binario de decisión | \(O(np \log n)\) | \(O(\text{profundidad})\) |
| SVR | Matriz de kernel y vectores de soporte | \(O(n^2)\) a \(O(n^3)\) | \(O(n_{sv} \cdot p)\) |

La matriz de diseño queda en **27 120 × 158** después del one-hot. KNN elige
fuerza bruta (`_fit_method='brute'`), no KD-tree, porque en 158 dimensiones el
árbol pierde ventaja. El árbol queda con profundidad 12 y 399 hojas. El MLP tiene
**28 673 parámetros** y 36 épocas. El SVR usa **13 833 vectores de soporte** de
27 120 hogares.

Tiempos medidos en el ajuste final sobre entrenamiento y la predicción de los
6 766 hogares de prueba:

| Modelo | Ajuste (s) | Predicción (s) |
|---|---:|---:|
| Regresión Lineal | 0,29 | 0,03 |
| KNN | 0,18 | 0,34 |
| MLP | 7,63 | 0,06 |
| Árbol de Decisión | 0,37 | 0,02 |
| SVR | 31,11 | 11,94 |

El SVR es el más caro en ambas fases: la matriz de kernel crece con \(n^2\) y la
predicción evalúa el kernel contra miles de vectores de soporte. Su ventaja en
prueba es de 0,0009 de RMSE; esa es la contrapartida a considerar.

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
│   ├── 01_desarrollo.ipynb      # notebook ejecutado del análisis principal
│   ├── 03_estabilidad.ipynb     # anexo: 10 reparticiones GroupShuffleSplit
│   └── figuras/                 # figuras principales del análisis
│       └── archivo/             # figuras complementarias y diagnóstico
├── scripts/
│   ├── 01_descargar_enaho.py    # descarga y descomprime los módulos
│   ├── 02_construir_dataset.py  # construye la base, el diccionario y el split
│   ├── 03_generar_resultados.py # figura y casos desde las predicciones
│   └── 04_diagnostico_capas_mlp.py # diagnóstico de profundidad (solo train)
├── requirements.txt
└── README.md
```

## Figuras del análisis

### Principales

Están en `notebooks/figuras/`:

| Archivo | Contenido |
|---|---|
| `distribucion_gasto.png` | Gasto en soles y logaritmo |
| `atipicos_gasto.png` | Boxplots de atípicos en soles y log |
| `correlaciones.png` | Matriz de correlación |
| `gasto_por_dominio.png` | Gasto mediano por dominio |
| `tuning_arbol.png` | Heatmap profundidad × hojas y brecha train-CV |
| `tuning_mlp.png` | Heatmap arquitectura × regularización |
| `comparacion_modelos.png` | Barras de RMSE y R² con error bars |
| `comparacion_predicciones.png` | Predicciones out-of-fold de los cinco modelos |
| `comparacion_predicciones_prueba.png` | Predicciones de los cinco modelos en prueba |
| `comparacion_predicciones_prueba_gauss.png` | Misma predicción con KDE gaussiano y barra de densidad |
| `comparacion_predicciones_prueba_gauss_elipse.png` | Modelo gaussiano bivariado: elipses 1σ y 2σ |
| `cv_vs_prueba.png` | RMSE y R² en CV vs prueba |
| `residuos_prueba.png` | Distribución de residuos y residuo contra predicción |
| `importancia_variables.png` | Importancia por permutación |
| `escalamiento.png` | Tiempo de ajuste vs tamaño de muestra |

### Complementarias

Están en `notebooks/figuras/archivo/` y se conservan para trazabilidad:

| Archivo | Contenido |
|---|---|
| `prueba_capas_mlp.png` | Diagnóstico de 1 a 4 capas ocultas del MLP |
| `ingreso_vs_gasto.png` | Relación ingreso-gasto en log |
| `tuning_knn.png` | RMSE vs número de vecinos |
| `tuning_svr.png` | Heatmap C × epsilon |
| `calibracion_deciles.png` | Calibración por deciles de predicción (diagnóstico) |
| `ranking_pliegues.png` | Estabilidad nivel 1: puesto por pliegue |
| `calibracion_por_decil_modelos.png` | Calibración por deciles de gasto real (prueba) |
| `calibracion_por_100_grupos.png` | Calibración por 100 percentiles de gasto real (prueba) |
| `errores_por_grupo_modelos.png` | RMSE por dominio y por quintil de ingreso, cinco modelos |
| `impacto_quitar_variables.png` | Aumento de RMSE al quitar bloques de variables |
| `estabilidad_groupshuffle.png` | Estabilidad nivel 2: RMSE medio y puesto en 10 reparticiones |
| `ecdf_errores.png` | ECDF del error absoluto |
| `error_por_dominio.png` | RMSE por dominio |

Las versiones anteriores del trabajo se eliminaron para no mezclar resultados
viejos con los actuales.

## Reproducción

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Descargar y descomprimir los módulos de ENAHO 2023
python scripts/01_descargar_enaho.py

# 2. Construir la base, el diccionario y la partición 80/20
python scripts/02_construir_dataset.py

# 3. Ejecutar el notebook principal
jupyter nbconvert --to notebook --execute --inplace notebooks/01_desarrollo.ipynb

# 4. Anexo de estabilidad (10 reparticiones por conglomerado)
jupyter nbconvert --to notebook --execute --inplace notebooks/03_estabilidad.ipynb

# 5. Regenerar la figura de prueba y los casos desde las predicciones
python scripts/03_generar_resultados.py

# 6. Diagnóstico de profundidad del MLP (opcional, solo entrenamiento)
python scripts/04_diagnostico_capas_mlp.py
```

La semilla es **42** y la partición queda guardada en la base; el notebook no
vuelve a sortearla. El hash de la base y las versiones quedan en
`resultados/manifiestos/modelo_manifiesto.json`.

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
7. **CV no anidada.** Los hiperparámetros y la comparación usan las mismas
   particiones; la prueba final es la salvaguarda. Una CV anidada sería más
   estricta, pero multiplicaría el costo.
8. **Prueba única.** El resultado es una estimación con incertidumbre muestral;
   se reportan intervalos bootstrap, no errores estándar de diseño.

## Prueba reproducible

El código, los datos y los resultados están en:

<https://github.com/Ismaelsalvador18/Proyecto-ENAHO-gasto>
