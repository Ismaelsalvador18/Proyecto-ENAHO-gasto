# Origen y construcción de los datos

## Fuente

- **Encuesta:** Encuesta Nacional de Hogares (ENAHO) 2023, metodología
  actualizada.
- **Productor:** Instituto Nacional de Estadística e Informática (INEI).
- **Sistema de microdatos:**
  <https://proyectos.inei.gob.pe/microdatos/>
- **Fecha de descarga:** 4 de diciembre de 2026.
- **Cobertura:** nacional, anual (enero–diciembre de 2023).

Los archivos se obtienen del portal de descarga del INEI:

```text
https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/906-Modulo01.zip
https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/906-Modulo02.zip
https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/906-Modulo05.zip
https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV/906-Modulo34.zip
```

El código de descarga es `906`, correspondiente a ENAHO 2023. En la entrega,
`data/raw/` conserva solo los **cuatro zips originales** (43 MB); los CSV se
extraen al ejecutar `scripts/01_descargar_enaho.py` y no se versionan.

> **Data final y limpieza.** La tabla que se usa para entrenar es
> `data/processed/enaho_2023_hogares.csv` (33 886 × 55). La auditoría completa
> —filas conservadas, duplicados, faltantes, outliers y partición— está en
> [`limpieza_datos.md`](limpieza_datos.md). No se eliminaron hogares: entraron
> 33 886 y salieron 33 886.

## Módulos usados

| Módulo | Archivo | Registros | Contenido |
|---|---|---:|---|
| 01 | `906-Modulo01/Enaho01-2023-100.csv` | 44 378 | Vivienda, servicios, activos y NBI |
| 02 | `906-Modulo02/Enaho01-2023-200.csv` | 119 747 | Características de los miembros |
| 05 | `906-Modulo05/Enaho01a-2023-500.csv` | 86 654 | Empleo e ingresos, personas de 14+ |
| 34 | `906-Modulo34/Sumaria-2023-12g.csv` | 33 886 | Sumaria: variables calculadas por hogar |

La sumaria `12g` es la versión con las variables de gasto e ingreso
recalculadas. Se lee con `sep=";"`, `decimal=","` y codificación `latin-1`.

El módulo 01 trae **44 378 registros**, pero solo **33 886** coinciden con la
sumaria y entran a la base final. Los **10 492** restantes no tienen registro en
la sumaria y no se usan. Del módulo 02 se usan **111 853** registros de miembros
(`P204 = 1`) de un total de 119 747 personas. El detalle está en
[`limpieza_datos.md`](limpieza_datos.md).

## Llave de unión

La unidad es el **hogar**. La llave se forma con tres campos:

```text
clave_hogar = CONGLOME (6 dígitos) + "-" + VIVIENDA (3) + "-" + HOGAR (2)
```

Los campos se convierten a texto, se rellenan con ceros a la izquierda y se
eliminan espacios. La sumaria tiene una fila por hogar y sirve de base; los
módulos 01, 02 y 05 se pegan a ella con validación uno a uno.

- Hogares en la sumaria: **33 886**.
- Hogares con registro en el módulo 01: **33 886**.
- Hogares con registro en el módulo 02: **33 886**.
- Hogares con registro en el módulo 05: **33 886**.
- Conglomerados: **5 359**.

## Variable objetivo

```text
gasto_pc_mes  = GASHOG2D / 12 / MIEPERHO
log_gasto_pc  = log(gasto_pc_mes)
```

- `GASHOG2D`: gasto total bruto anual del hogar, en soles de 2023.
- `MIEPERHO`: número de miembros del hogar.
- La división entre 12 lleva el gasto anual a meses.
- La división entre `MIEPERHO` lo hace comparable entre hogares de distinto
  tamaño.

Resumen del target:

| Estadístico | Valor |
|---|---:|
| Media del log | 6,5019 |
| Desviación estándar del log | 0,6843 |
| Mínimo del log | 3,5233 |
| Máximo del log | 9,2824 |
| Mediana del gasto per cápita | S/ 660,56 |
| Media del gasto per cápita | S/ 847,17 |
| Asimetría del gasto original | 3,075 |
| Asimetría del logaritmo | 0,102 |

No hay hogares con gasto cero, gasto negativo ni cero miembros. No se recorta el
target: los valores altos son plausibles y el logaritmo ya reduce su influencia.

## Variables construidas

### Composición del hogar (módulo 02)

Se consideran miembros del hogar los registros con `P204 == 1`; así se reproduce
exactamente `MIEPERHO` en los 33 886 hogares.

| Variable | Construcción |
|---|---|
| `n_menores_15` | Personas con edad menor a 15 |
| `n_adultos_65` | Personas con edad de 65 o más |
| `n_15_64` | Personas de 15 a 64 años |
| `n_mujeres` | Personas con `P207 == 2` |
| `edad_promedio` | Edad promedio de los miembros |
| `dependencia` | `(n_menores_15 + n_adultos_65) / n_15_64` |
| `ratio_perceptores` | `PERCEPHO / MIEPERHO` |
| `jefe_edad` | Edad del jefe (`P203 == 1`) |
| `jefe_mujer` | 1 si el jefe es mujer |
| `jefe_casado` | 1 si el jefe es conviviente o casado (`P209` 1 o 2) |

### Educación y empleo (módulo 05)

El módulo 05 cubre a las personas de 14 años o más. `P301A` es el nivel
educativo y `OCU500 == 1` indica que la persona está ocupada.

| Variable | Construcción |
|---|---|
| `n_ocupados` | Personas con `OCU500 == 1` |
| `tasa_ocupacion` | `n_ocupados / n_15_64` |
| `share_educ_secundaria` | Proporción con `P301A >= 6` |
| `share_educ_superior` | Proporción con `P301A >= 7` |
| `educ_promedio_anios` | Promedio de años de educación |
| `jefe_nivel_educativo` | `P301A` del jefe |
| `jefe_educ_anios` | Años de educación del jefe |
| `jefe_ocupado` | 1 si el jefe tiene `OCU500 == 1` |

Equivalencia de años de educación usada para `P301A`:

| Código | Nivel | Años |
|---:|---|---:|
| 1 | Sin nivel | 0 |
| 2 | Inicial | 0 |
| 3 | Primaria incompleta | 3 |
| 4 | Primaria completa | 6 |
| 5 | Secundaria incompleta | 9 |
| 6 | Secundaria completa | 11 |
| 7 | Superior no universitaria incompleta | 12 |
| 8 | Superior no universitaria completa | 14 |
| 9 | Superior universitaria incompleta | 13 |
| 10 | Superior universitaria completa | 16 |
| 11 | Maestría o doctorado | 18 |
| 12 | Básica especial | 6 |

### Vivienda, servicios y activos (módulo 01)

| Variable | Origen |
|---|---|
| `tipo_vivienda` | `P101` |
| `material_paredes` | `P102` |
| `material_pisos` | `P103` |
| `material_techo` | `P103A` |
| `habitaciones` | `P104` |
| `dormitorios` | `P104A` |
| `hacinamiento` | `miembros / max(dormitorios, 1)` |
| `tenencia` | `P105A` |
| `fuente_agua` | `P110` |
| `servicio_higienico` | `P111A` |
| `servicio_electrico` | `P112A` |
| `combustible` | `P113A` |
| `tiene_telefono_fijo` | `P1141` |
| `tiene_celular` | `P1142` |
| `tiene_tv_cable` | `P1143` |
| `tiene_internet` | `P1144` |
| `nbi_total` | Suma de `NBI1` a `NBI5` |

### Ingreso

```text
ingreso_pc_mes = INGHOG2D / 12 / MIEPERHO
log_ingreso_pc = log(max(ingreso_pc_mes, 1))
```

`INGHOG2D` es el ingreso neto anual del hogar. El límite inferior de 1 evita el
logaritmo de cero; en la práctica todos los hogares tienen ingreso positivo.

## Variables excluidas

| Variable | Motivo |
|---|---|
| `GASHOG2D`, `GASHOG1D` y componentes del gasto | Son el target o partes del target; producirían fuga |
| `POBREZA` | Se deriva del gasto per cápita y de la línea de pobreza |
| `ESTRSOCIAL` | Índice socioeconómico compuesto que resume gasto, educación y vivienda |

## Faltantes y tratamiento

| Variable | % faltante | Tratamiento |
|---|---:|---|
| `dependencia` | 12,50 | Mediana dentro del pipeline + indicador `sin_15_64` |
| `tasa_ocupacion` | 12,50 | Mediana dentro del pipeline + indicador `sin_15_64` |
| `servicio_electrico` | 6,65 | Moda dentro del pipeline |
| `combustible` | 1,76 | Moda dentro del pipeline |
| Variables de vivienda restantes | ≈1,10 | Moda o mediana dentro del pipeline |
| `jefe_educ_anios` | 0,03 | Mediana dentro del pipeline |

Los 12,5 % de hogares sin `dependencia` y `tasa_ocupacion` no son un error: son
hogares sin personas de 15 a 64 años, donde el cociente no está definido. El
indicador `sin_15_64` permite que el modelo distinga ese caso.

Toda imputación se aprende **solo con el conjunto de entrenamiento** de cada
partición, dentro de un `Pipeline` de scikit-learn.

## Separación de datos

La unidad de split es el **conglomerado** (`CONGLOME`): todos los hogares de un
conglomerado caen en el mismo lado. No se divide por hogar ni por departamento.
El **dominio** se usa solo para estratificar; no es la unidad de split. Se usa
semilla 42.

| Partición | Hogares | Conglomerados |
|---|---:|---:|
| Entrenamiento | 27 120 | 4 287 |
| Prueba | 6 766 | 1 072 |

Las intersecciones de conglomerados entre particiones son cero. La partición
queda guardada en la columna `split` de la base y en
`resultados/manifiestos/split_manifest.json`.

**¿Por qué dos grupos y no tres?** La validación de un tercer grupo repetía la
comparación de la validación cruzada y no tomaba decisiones adicionales. Con dos
grupos:

| Grupo | Decisión | Qué se hace |
|---|---|---|
| Entrenamiento | Ajuste y comparación | Se buscan hiperparámetros con `GroupKFold(5)` y se compara con predicciones out-of-fold. |
| Prueba | Medición | Se evalúa una sola vez, al final; no se usa para elegir. |

La comparación out-of-fold usa todos los hogares de entrenamiento y es más
estable que un único 15 % de validación. La prueba sigue siendo ciega.

## Archivos generados

| Archivo | Contenido |
|---|---|
| `data/processed/enaho_2023_hogares.csv` | Base de modelado limpia (33 886 × 55) |
| `documentacion/diccionario_variables.csv` | Diccionario de las 55 variables |
| `resultados/manifiestos/split_manifest.json` | Semilla, tamaños, auditoría y hash |
| `resultados/metricas/balance_split.csv` | Hogares por dominio y partición |
| `resultados/metricas/auditoria_limpieza.csv` | Controles de filas, target y outliers |
| `resultados/metricas/faltantes_por_columna.csv` | Porcentaje de faltantes por variable |
| `resultados/metricas/atipicos_criterios.csv` | Criterios, límites y conteos de atípicos |
| `resultados/metricas/ajuste_hiperparametros.csv` | Configuraciones evaluadas y RMSE CV/train |
| `resultados/metricas/comparacion_modelos.csv` | Métricas de los cinco modelos en CV out-of-fold |
| `resultados/metricas/evaluacion_prueba.csv` | Métricas finales de los cinco modelos y línea base |
| `resultados/metricas/sensibilidad.csv` | Sin ingreso, sin outliers, ponderado y smearing |
| `resultados/metricas/importancia_variables.csv` | Importancia por permutación |
| `resultados/metricas/errores_dominio.csv` | RMSE/R² por dominio |
| `resultados/metricas/errores_quintil.csv` | RMSE/R² por quintil de ingreso |
| `resultados/metricas/calibracion_deciles.csv` | Promedio real vs predicho por decil |
| `resultados/metricas/escalamiento.csv` | Tiempo de ajuste vs tamaño de muestra |
| `resultados/predicciones/predicciones_prueba.csv` | Predicciones de los cinco modelos en los 6 766 hogares de prueba |
| `resultados/predicciones/casos_prueba.csv` | Ocho casos individuales con error de cada modelo |
| `resultados/manifiestos/modelo_manifiesto.json` | Versiones, hash, parámetros y métricas |

Hash SHA-256 de la base final:

```text
29fe95dfcec1a500456c183cc2a639cc991ece9c6469b161ee931f2d1bb61168
```

## Reproducción

```bash
python scripts/01_descargar_enaho.py
python scripts/02_construir_dataset.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_desarrollo.ipynb
```

El primer script omite la descarga si los archivos ya existen; `--force` obliga a
descargarlos de nuevo.
