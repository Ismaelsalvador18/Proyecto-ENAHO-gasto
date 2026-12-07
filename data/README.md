# `data` — solo datasets

Aquí no hay métricas, predicciones ni manifiestos del modelo. Eso está en
[`../resultados/`](../resultados/).

## Data inicial

```text
data/raw/
├── 906-Modulo01.zip
├── 906-Modulo02.zip
├── 906-Modulo05.zip
└── 906-Modulo34.zip
```

Son los **cuatro zips originales del INEI** (43 MB). No se versionan y se
descargan/descomprimen con `scripts/01_descargar_enaho.py`.

## Data limpia

```text
data/processed/enaho_2023_hogares.csv
```

**33 886 hogares × 55 columnas.** Es la única tabla de modelado: identificadores,
43 predictores, target `log_gasto_pc` y columna `split`.

## Estructura

```text
data/
├── raw/                         # datos iniciales del INEI (zips)
├── processed/
│   └── enaho_2023_hogares.csv   # dataset limpio
└── README.md
```

## Documentación relacionada

- Diccionario de variables: [`../documentacion/diccionario_variables.csv`](../documentacion/diccionario_variables.csv)
- Auditoría de limpieza: [`../documentacion/limpieza_datos.md`](../documentacion/limpieza_datos.md)
- Origen y transformaciones: [`../documentacion/origen_datos.md`](../documentacion/origen_datos.md)
- Resultados del modelo: [`../resultados/README.md`](../resultados/README.md)

## Resumen de limpieza

- 33 886 hogares de entrada → 33 886 de salida. **No se eliminaron hogares.**
- 0 claves duplicadas, 0 target inválido, 0 gasto ≤ 0, 0 hogares sin miembros.
- Criterio principal de atípicos: IQR 1,5 en el log del target (264 casos: 81
  bajos y 183 altos); complementos IQR en soles (1 927), percentiles 0,5/99,5
  (340) y banderas < S/ 50 (4) y < S/ 100 (63). No se elimina ningún hogar.
- Faltantes estructurales imputados dentro del `Pipeline`, no en el CSV.
- Partición **80/20** por conglomerado (27 120 entrenamiento / 6 766 prueba),
  con 0 intersecciones.
