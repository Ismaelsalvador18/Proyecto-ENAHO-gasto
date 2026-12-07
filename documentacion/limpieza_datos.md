# Limpieza y auditoría de datos

Este documento responde tres preguntas concretas:

1. **¿Cuál es la data final?**
   `data/processed/enaho_2023_hogares.csv` — 33 886 hogares × 55 columnas.
2. **¿Qué se limpió?**
   Llaves, tipos, duplicados, uniones y variables derivadas. **No se eliminaron
   hogares**: entraron 33 886 y salieron 33 886.
3. **¿Qué no se limpió?**
   No se imputaron valores en el CSV ni se recortaron outliers. La imputación
   ocurre dentro del `Pipeline`, solo con datos de entrenamiento.

## 1. Insumos y base final

| Insumo | Registros | Unidad | Resultado |
|---|---:|---|---|
| `Sumaria-2023-12g.csv` (módulo 34) | 33 886 | hogar | Base de unión y target |
| `Enaho01-2023-100.csv` (módulo 01) | 44 378 | vivienda/hogar | 33 886 hogares usados; 10 492 registros no están en la sumaria |
| `Enaho01-2023-200.csv` (módulo 02) | 119 747 | persona | 111 853 miembros (`P204=1`); 4 407 no miembros; 3 487 sin dato |
| `Enaho01a-2023-500.csv` (módulo 05) | 86 654 | persona de 14+ | Agregado a 33 886 hogares |
| **Base final** | **33 886** | **hogar** | **33 886 × 55** |

La sumaria es la base maestra: define qué hogares existen. Los módulos 01, 02 y
05 se pegan a ella con la llave `CONGLOME–VIVIENDA–HOGAR`. La cobertura de esa
llave es 100 %: los 33 886 hogares de la sumaria tienen registro en los tres
módulos.

## 2. Controles de integridad

| Control | Resultado |
|---|---:|
| Filas en la base final | 33 886 |
| Claves `clave_hogar` únicas | 33 886 |
| Claves duplicadas | 0 |
| Hogares con target faltante | 0 |
| Hogares con gasto ≤ 0 | 0 |
| Hogares con 0 miembros | 0 |
| Hogares sin registro en módulo 01 | 0 |
| Hogares sin registro en módulo 02 | 0 |
| Hogares sin registro en módulo 05 | 0 |
| Intersecciones de conglomerados entre splits | 0 |

## 3. Qué se hizo antes de modelar

1. **Normalización de llaves.** `CONGLOME`, `VIVIENDA` y `HOGAR` se convirtieron
   a texto, se rellenaron con ceros y se unieron con un separador.
2. **Tipos numéricos.** Variables de gasto, ingreso, edad, educación y códigos
   categóricos se convirtieron a numérico; los códigos inválidos pasan a `NaN`.
3. **Deduplicación del módulo 01.** Se conservó una fila por hogar.
4. **Filtro de miembros.** En el módulo 02 se usó `P204 = 1` para quedarse con
   los miembros del hogar; así se reproduce `MIEPERHO`.
5. **Agregación por hogar.** Composición, jefatura, educación y empleo se
   resumieron a una fila por hogar antes de unir.
6. **Variables derivadas.** Target, ingreso per cápita, dependencia, ocupación,
   hacinamiento y NBI se construyeron con fórmulas documentadas.
7. **Exclusión de fuga.** No se usan `GASHOG2D`, `GASHOG1D`, componentes del
   gasto, `POBREZA` ni `ESTRSOCIAL` como predictores.
8. **Partición fija.** 80 % entrenamiento y 20 % prueba, por conglomerado y
   estratificada por dominio, semilla 42. La comparación y el ajuste de
   hiperparámetros usan `GroupKFold(5)` dentro del entrenamiento.

## 4. Faltantes: no se imputan en el CSV

El CSV final **conserva los faltantes**. La imputación se aprende dentro del
`Pipeline` de scikit-learn, únicamente con el conjunto de entrenamiento de cada
partición. Así se evita fuga de información.

| Variable | Faltantes | % | Tratamiento |
|---|---:|---:|---|
| `dependencia` | 4 236 | 12,50 | mediana + indicador `sin_15_64` |
| `tasa_ocupacion` | 4 236 | 12,50 | mediana + indicador `sin_15_64` |
| `servicio_electrico` | 2 254 | 6,65 | moda |
| `combustible` | 595 | 1,76 | moda |
| `tipo_vivienda`, `material_paredes`, `material_pisos`, `material_techo`, `habitaciones`, `dormitorios`, `hacinamiento` | 373 cada una | 1,10 | moda o mediana |
| `jefe_nivel_educativo`, `jefe_educ_anios` | 11 cada una | 0,03 | mediana |

**20,03 % de los hogares** tiene al menos un faltante en alguna columna. No se
eliminó ninguno: eliminarlos sesgaría la muestra y perdería hogares sin personas
de 15 a 64, que son justamente un grupo de interés.

## 5. Outliers: se conservan

| Concepto | Valor |
|---|---:|
| Gasto per cápita mínimo | S/ 33,90 |
| Gasto per cápita mediano | S/ 660,56 |
| Gasto per cápita máximo | S/ 10 746,71 |
| Outliers del log target (regla 1,5 × IQR) | 264 (0,78 %) |
| Outliers en soles (regla 1,5 × IQR) | 1 927 (5,7 %) |
| Outliers eliminados | **0** |

No se recorta el target: los gastos altos son plausibles y el logaritmo reduce su
influencia. El efecto de la cola alta se reporta con el MAE en soles y con el
análisis de casos individuales.

## 6. Partición: por qué dos grupos

| Grupo | Hogares | Conglomerados | Uso |
|---|---:|---:|---|
| Entrenamiento | 27 120 | 4 287 | Ajustar hiperparámetros y comparar con `GroupKFold(5)` |
| Prueba | 6 766 | 1 072 | Evaluar una sola vez, al final |

**Justificación.** La versión anterior separaba desarrollo, validación y prueba.
La validación terminaba haciendo lo mismo que la validación cruzada: comparar los
cinco modelos ya ajustados. No tomaba ninguna decisión adicional y reducía los
datos disponibles para entrenar. Con dos grupos:

- **Entrenamiento → ajuste y comparación.** Cada modelo se ajusta con
  `GroupKFold(5)` y se compara con predicciones **out-of-fold**: cada hogar es
  predicho por un modelo que no lo vio.
- **Prueba → medición final.** Se usa una sola vez, después de congelar la
  decisión. No se usa para elegir variables, modelos ni hiperparámetros.

La separación es por **conglomerado**, no por hogar, para que hogares vecinos no
queden en grupos distintos. Las intersecciones son cero. El test se evalúa una
sola vez a los cinco modelos para reportar; la selección se hizo antes, con la
validación cruzada.

## 7. Reproducir la auditoría

```bash
python scripts/02_construir_dataset.py
python scripts/03_generar_resultados.py
```

Hash SHA-256 de la base final:

```text
29fe95dfcec1a500456c183cc2a639cc991ece9c6469b161ee931f2d1bb61168
```

Si el hash cambia, cambió la base: revisar versión de los insumos o del código.
