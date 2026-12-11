#!/usr/bin/env python3
"""Construye la base de hogares de ENAHO 2023 para el modelo de gasto.

Entradas (data/raw):
  - 906-Modulo34/Sumaria-2023-12g.csv  (base sumaria, un registro por hogar)
  - 906-Modulo01/Enaho01-2023-100.csv  (vivienda y hogar)
  - 906-Modulo02/Enaho01-2023-200.csv  (miembros del hogar)
  - 906-Modulo05/Enaho01a-2023-500.csv (empleo e ingresos, personas de 14+)

Salida:
  - data/processed/enaho_2023_hogares.csv      (dataset limpio)
  - documentacion/diccionario_variables.csv    (diccionario de las 55 columnas)
  - resultados/manifiestos/split_manifest.json (partición 80/20 y hash)
  - resultados/metricas/auditoria_limpieza.csv (controles de calidad)
  - resultados/metricas/faltantes_por_columna.csv
  - resultados/metricas/atipicos_criterios.csv (criterios y conteos)

La unidad de análisis es el hogar. El target es el logaritmo del gasto total
mensual per cápita: log(GASHOG2D / 12 / MIEPERHO). La partición es 80 %
entrenamiento y 20 % prueba, por conglomerado y estratificada por dominio.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"
DOCUMENTACION = RAIZ / "documentacion"
MANIFIESTOS = RAIZ / "resultados" / "manifiestos"
METRICAS = RAIZ / "resultados" / "metricas"
for carpeta in (PROC, DOCUMENTACION, MANIFIESTOS, METRICAS):
    carpeta.mkdir(parents=True, exist_ok=True)

SEMILLA = 42
FRACCION_PRUEBA = 0.20  # 20 % prueba; el 80 % restante se usa con validación cruzada

ENTRADAS = [
    RAW / "906-Modulo34" / "Sumaria-2023-12g.csv",
    RAW / "906-Modulo01" / "Enaho01-2023-100.csv",
    RAW / "906-Modulo02" / "Enaho01-2023-200.csv",
    RAW / "906-Modulo05" / "Enaho01a-2023-500.csv",
]

faltantes = [str(ruta) for ruta in ENTRADAS if not ruta.exists()]
if faltantes:
    raise SystemExit(
        "Faltan archivos de entrada:\n  "
        + "\n  ".join(faltantes)
        + "\nEjecuta primero: python scripts/01_descargar_enaho.py"
    )

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def leer_csv(ruta: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(ruta, encoding="latin-1", low_memory=False, **kwargs)


def normalizar_clave(df: pd.DataFrame) -> pd.DataFrame:
    """Crea una clave de hogar estable a partir de conglome-vivienda-hogar."""
    for col, ancho in [("CONGLOME", 6), ("VIVIENDA", 3), ("HOGAR", 2)]:
        df[col] = df[col].astype("string").str.strip().str.zfill(ancho)
    df["clave_hogar"] = (
        df["CONGLOME"] + "-" + df["VIVIENDA"] + "-" + df["HOGAR"]
    )
    return df


def a_numerico(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    for col in columnas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# 1. Base sumaria: target y variables de diseño
# ---------------------------------------------------------------------------
sumaria = leer_csv(
    RAW / "906-Modulo34" / "Sumaria-2023-12g.csv",
    sep=";",
    decimal=",",
    dtype={"CONGLOME": "string", "VIVIENDA": "string", "HOGAR": "string", "UBIGEO": "string"},
    usecols=[
        "AÑO", "MES", "CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "DOMINIO",
        "ESTRATO", "MIEPERHO", "TOTMIEHO", "PERCEPHO", "INGHOG2D", "GASHOG2D",
        "GASHOG1D", "FACTOR07",
    ],
)
sumaria = normalizar_clave(sumaria)
sumaria = a_numerico(
    sumaria,
    ["MES", "DOMINIO", "ESTRATO", "MIEPERHO", "TOTMIEHO", "PERCEPHO",
     "INGHOG2D", "GASHOG2D", "GASHOG1D", "FACTOR07"],
)
sumaria["UBIGEO"] = sumaria["UBIGEO"].astype("string").str.strip().str.zfill(6)

# ---------------------------------------------------------------------------
# 2. Módulo 1: vivienda y servicios
# ---------------------------------------------------------------------------
cols_m1 = [
    "CONGLOME", "VIVIENDA", "HOGAR", "P101", "P102", "P103", "P103A",
    "P104", "P104A", "P105A", "P110", "P111A", "P112A", "P113A",
    "P1141", "P1142", "P1143", "P1144",
    "NBI1", "NBI2", "NBI3", "NBI4", "NBI5",
]
m1 = leer_csv(RAW / "906-Modulo01" / "Enaho01-2023-100.csv", usecols=cols_m1)
m1 = normalizar_clave(m1)
m1 = a_numerico(m1, cols_m1[3:])
m1 = m1.drop_duplicates("clave_hogar").drop(columns=["CONGLOME", "VIVIENDA", "HOGAR"])

# ---------------------------------------------------------------------------
# 3. Módulo 2: composición y jefatura del hogar
# ---------------------------------------------------------------------------
cols_m2 = [
    "CONGLOME", "VIVIENDA", "HOGAR", "CODPERSO",
    "P203", "P204", "P207", "P208A", "P209",
]
m2 = leer_csv(RAW / "906-Modulo02" / "Enaho01-2023-200.csv", usecols=cols_m2)
m2 = normalizar_clave(m2)
m2 = a_numerico(m2, ["P203", "P204", "P207", "P208A", "P209"])

# Solo miembros del hogar (P204 == 1). Así se reproduce MIEPERHO.
miembros = m2[m2["P204"] == 1].copy()
miembros["es_menor_15"] = (miembros["P208A"] < 15).astype(int)
miembros["es_adulto_65"] = (miembros["P208A"] >= 65).astype(int)
miembros["es_15_64"] = ((miembros["P208A"] >= 15) & (miembros["P208A"] < 65)).astype(int)
miembros["es_mujer"] = (miembros["P207"] == 2).astype(int)
miembros["es_jefe"] = (miembros["P203"] == 1).astype(int)

composicion = miembros.groupby("clave_hogar").agg(
    n_menores_15=("es_menor_15", "sum"),
    n_adultos_65=("es_adulto_65", "sum"),
    n_15_64=("es_15_64", "sum"),
    n_mujeres=("es_mujer", "sum"),
    edad_promedio=("P208A", "mean"),
    n_miembros_calc=("P203", "size"),
)

jefes = miembros[miembros["es_jefe"] == 1].copy()
jefes = jefes.rename(columns={"P208A": "jefe_edad", "P207": "jefe_sexo", "P209": "jefe_estado_civil"})
jefes["jefe_mujer"] = (jefes["jefe_sexo"] == 2).astype(int)
jefes["jefe_casado"] = jefes["jefe_estado_civil"].isin([1, 2]).astype(int)
jefes = jefes[["clave_hogar", "jefe_edad", "jefe_mujer", "jefe_casado"]]

# ---------------------------------------------------------------------------
# 4. Módulo 5: educación y empleo (personas de 14 años a más)
# ---------------------------------------------------------------------------
cols_m5 = [
    "CONGLOME", "VIVIENDA", "HOGAR", "CODPERSO",
    "P203", "P301A", "OCU500",
]
m5 = leer_csv(RAW / "906-Modulo05" / "Enaho01a-2023-500.csv", usecols=cols_m5)
m5 = normalizar_clave(m5)
m5 = a_numerico(m5, ["P203", "P301A", "OCU500"])

ANIOS_EDUCACION = {
    1: 0, 2: 0, 3: 3, 4: 6, 5: 9, 6: 11,
    7: 12, 8: 14, 9: 13, 10: 16, 11: 18, 12: 6,
}
m5["educ_anios"] = m5["P301A"].map(ANIOS_EDUCACION)
m5["ocupado"] = (m5["OCU500"] == 1).astype(int)

empleo = m5.groupby("clave_hogar").agg(
    n_ocupados=("ocupado", "sum"),
    share_educ_secundaria=("P301A", lambda s: (s >= 6).mean()),
    share_educ_superior=("P301A", lambda s: (s >= 7).mean()),
    educ_promedio_anios=("educ_anios", "mean"),
)

jefe_m5 = m5[m5["P203"] == 1].copy()
jefe_m5 = jefe_m5.rename(columns={"P301A": "jefe_nivel_educativo", "OCU500": "jefe_pea"})
jefe_m5["jefe_educ_anios"] = jefe_m5["jefe_nivel_educativo"].map(ANIOS_EDUCACION)
jefe_m5["jefe_ocupado"] = (jefe_m5["jefe_pea"] == 1).astype(int)
jefe_m5 = jefe_m5[["clave_hogar", "jefe_nivel_educativo", "jefe_educ_anios", "jefe_ocupado"]]

# ---------------------------------------------------------------------------
# 5. Unión y variables derivadas
# ---------------------------------------------------------------------------
datos = (
    sumaria
    .merge(m1, on="clave_hogar", how="left", validate="one_to_one")
    .merge(composicion, on="clave_hogar", how="left", validate="one_to_one")
    .merge(jefes, on="clave_hogar", how="left", validate="one_to_one")
    .merge(empleo, on="clave_hogar", how="left", validate="one_to_one")
    .merge(jefe_m5, on="clave_hogar", how="left", validate="one_to_one")
)

datos = datos.rename(columns={
    "MIEPERHO": "miembros",
    "TOTMIEHO": "personas_hogar",
    "PERCEPHO": "perceptores",
    "INGHOG2D": "ingreso_anual_hogar",
    "GASHOG2D": "gasto_anual_hogar",
    "GASHOG1D": "gasto_monetario_anual",
    "FACTOR07": "factor_expansion",
    "DOMINIO": "dominio_codigo",
    "ESTRATO": "estrato",
    "MES": "mes",
})

# Target y variables económicas
datos["gasto_pc_mes"] = datos["gasto_anual_hogar"] / 12 / datos["miembros"]
datos["log_gasto_pc"] = np.log(datos["gasto_pc_mes"])
datos["ingreso_pc_mes"] = datos["ingreso_anual_hogar"] / 12 / datos["miembros"]
datos["log_ingreso_pc"] = np.log(datos["ingreso_pc_mes"].clip(lower=1))

# Composición
datos["ratio_perceptores"] = datos["perceptores"] / datos["miembros"]
datos["dependencia"] = (
    (datos["n_menores_15"] + datos["n_adultos_65"]) / datos["n_15_64"].replace(0, np.nan)
)
datos["tasa_ocupacion"] = datos["n_ocupados"] / datos["n_15_64"].replace(0, np.nan)

# Vivienda
datos["hacinamiento"] = datos["miembros"] / datos["P104A"].clip(lower=1)
datos["nbi_total"] = datos[["NBI1", "NBI2", "NBI3", "NBI4", "NBI5"]].sum(axis=1)

# ---------------------------------------------------------------------------
# 6. Etiquetas legibles
# ---------------------------------------------------------------------------
DEPARTAMENTOS = {
    "01": "Amazonas", "02": "Áncash", "03": "Apurímac", "04": "Arequipa",
    "05": "Ayacucho", "06": "Cajamarca", "07": "Callao", "08": "Cusco",
    "09": "Huancavelica", "10": "Huánuco", "11": "Ica", "12": "Junín",
    "13": "La Libertad", "14": "Lambayeque", "15": "Lima", "16": "Loreto",
    "17": "Madre de Dios", "18": "Moquegua", "19": "Pasco", "20": "Piura",
    "21": "Puno", "22": "San Martín", "23": "Tacna", "24": "Tumbes",
    "25": "Ucayali",
}
DOMINIOS = {
    1: "Costa Norte", 2: "Costa Centro", 3: "Costa Sur",
    4: "Sierra Norte", 5: "Sierra Centro", 6: "Sierra Sur",
    7: "Selva", 8: "Lima Metropolitana",
}
VIVIENDA = {
    1: "Casa independiente", 2: "Departamento en edificio", 3: "Vivienda en quinta",
    4: "Casa de vecindad", 5: "Choza o cabaña", 6: "Vivienda improvisada",
    7: "Local no destinado a vivienda", 8: "Otro",
}
PAREDES = {
    1: "Ladrillo o bloque", 2: "Piedra o sillar", 3: "Adobe", 4: "Tapia",
    5: "Quincha", 6: "Piedra con barro", 7: "Madera", 8: "Triplay/calamina/estera",
    9: "Otro",
}
PISOS = {
    1: "Parquet o madera", 2: "Láminas asfálticas/vinílicas", 3: "Losetas/terrazos",
    4: "Madera", 5: "Cemento", 6: "Tierra", 7: "Otro",
}
TECHOS = {
    1: "Concreto armado", 2: "Madera", 3: "Tejas", 4: "Calamina/fibra de cemento",
    5: "Caña o estera", 6: "Triplay/estera/carrizo", 7: "Paja/hojas de palmera", 8: "Otro",
}
TENENCIA = {
    1: "Alquilada", 2: "Propia pagada", 3: "Propia por invasión",
    4: "Propia a plazos", 5: "Cedida por trabajo", 6: "Cedida por otro hogar", 7: "Otra",
}
AGUA = {
    1: "Red pública dentro", 2: "Red pública fuera", 3: "Pilón público",
    4: "Camión cisterna", 5: "Pozo", 6: "Manantial", 7: "Otra",
    8: "Río/acequia/lago",
}
SANITARIO = {
    1: "Red pública dentro", 2: "Red pública fuera", 3: "Letrina con tratamiento",
    4: "Pozo séptico", 5: "Pozo ciego/negro", 6: "Río/acequia", 7: "Otra",
    9: "Campo abierto",
}
ELECTRICIDAD = {1: "Medidor exclusivo", 2: "Medidor colectivo", 3: "Otro"}
COMBUSTIBLE = {
    1: "Electricidad", 2: "Gas GLP", 3: "Gas natural", 5: "Carbón",
    6: "Leña", 7: "Otro", 8: "No cocinan", 9: "Missing",
}

datos["departamento"] = datos["UBIGEO"].str[:2].map(DEPARTAMENTOS)
datos["dominio"] = datos["dominio_codigo"].map(DOMINIOS)
datos["tipo_vivienda"] = datos["P101"].map(VIVIENDA)
datos["material_paredes"] = datos["P102"].map(PAREDES)
datos["material_pisos"] = datos["P103"].map(PISOS)
datos["material_techo"] = datos["P103A"].map(TECHOS)
datos["tenencia"] = datos["P105A"].map(TENENCIA)
datos["fuente_agua"] = datos["P110"].map(AGUA)
datos["servicio_higienico"] = datos["P111A"].map(SANITARIO)
datos["servicio_electrico"] = datos["P112A"].map(ELECTRICIDAD)
datos["combustible"] = datos["P113A"].map(COMBUSTIBLE)

datos = datos.rename(columns={
    "P104": "habitaciones",
    "P104A": "dormitorios",
    "P1141": "tiene_telefono_fijo",
    "P1142": "tiene_celular",
    "P1143": "tiene_tv_cable",
    "P1144": "tiene_internet",
})

# ---------------------------------------------------------------------------
# 7. Separación por conglomerado (evita fuga entre hogares vecinos)
# ---------------------------------------------------------------------------
# Unidad de split: CONGLOME. Todos los hogares de un conglomerado caen en el
# mismo lado. No se divide por hogar, por departamento ni por región.
# Estratificación: dominio_predominante del conglomerado (los 8 dominios ENAHO).
# El 80/20 se aplica a la lista de 5 359 conglomerados; los hogares resultantes
# son una consecuencia del tamaño desigual de cada conglomerado.
def construir_split_por_conglomerado(datos, fraccion_prueba, semilla):
    conglomerados = (
        datos.groupby("CONGLOME", as_index=False)
        .agg(
            dominio_predominante=("dominio", lambda s: s.mode().iloc[0]),
            n_dominios=("dominio", "nunique"),
            hogares=("clave_hogar", "size"),
        )
        .rename(columns={"CONGLOME": "conglome"})
    )
    entrenamiento_cg, prueba_cg = train_test_split(
        conglomerados,
        test_size=fraccion_prueba,
        stratify=conglomerados["dominio_predominante"],
        random_state=semilla,
    )
    mapa_split = {}
    for nombre, bloque in [
        ("entrenamiento", entrenamiento_cg),
        ("prueba", prueba_cg),
    ]:
        mapa_split.update({cg: nombre for cg in bloque["conglome"]})
    datos["split"] = datos["CONGLOME"].map(mapa_split)
    assert datos["split"].notna().all(), "Hay conglomerados sin asignación de split."
    assert not (
        set(entrenamiento_cg["conglome"]) & set(prueba_cg["conglome"])
    ), "Un conglomerado quedó en entrenamiento y prueba."
    return datos, entrenamiento_cg, prueba_cg, conglomerados, mapa_split


datos, entrenamiento_cg, prueba_cg, conglomerados, mapa_split = (
    construir_split_por_conglomerado(datos, FRACCION_PRUEBA, SEMILLA)
)
balance_split = pd.crosstab(datos["dominio"], datos["split"], margins=True)
balance_split = balance_split[["entrenamiento", "prueba", "All"]]
balance_split.to_csv(METRICAS / "balance_split.csv", encoding="utf-8")

print(f"Conglomerados con más de un dominio: {(conglomerados['n_dominios'] > 1).sum()}")
print(f"Conglomerados train/test: {len(entrenamiento_cg):,} / {len(prueba_cg):,}")
print(balance_split.to_string())

# ---------------------------------------------------------------------------
# 8. Guardar
# ---------------------------------------------------------------------------
columnas_salida = [
    "clave_hogar", "CONGLOME", "VIVIENDA", "HOGAR", "UBIGEO", "departamento",
    "dominio", "estrato", "mes", "split", "factor_expansion",
    "miembros", "personas_hogar", "perceptores", "ratio_perceptores",
    "n_menores_15", "n_adultos_65", "n_15_64", "n_mujeres", "edad_promedio",
    "dependencia", "jefe_edad", "jefe_mujer", "jefe_casado",
    "jefe_nivel_educativo", "jefe_educ_anios", "jefe_ocupado",
    "n_ocupados", "tasa_ocupacion", "share_educ_secundaria",
    "share_educ_superior", "educ_promedio_anios",
    "habitaciones", "dormitorios", "hacinamiento",
    "tipo_vivienda", "material_paredes", "material_pisos", "material_techo",
    "tenencia", "fuente_agua", "servicio_higienico", "servicio_electrico",
    "combustible", "tiene_telefono_fijo", "tiene_celular", "tiene_tv_cable",
    "tiene_internet", "nbi_total",
    "ingreso_anual_hogar", "ingreso_pc_mes", "log_ingreso_pc",
    "gasto_anual_hogar", "gasto_pc_mes", "log_gasto_pc",
]
datos[columnas_salida].to_csv(PROC / "enaho_2023_hogares.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------------
# 9. Diccionario de variables: una fila por columna de la base final
# ---------------------------------------------------------------------------
diccionario = pd.DataFrame(
    [
        ("clave_hogar", "Identificador único del hogar: CONGLOME-VIVIENDA-HOGAR.", "identificador", "construida", "identificador"),
        ("CONGLOME", "Código del conglomerado de muestreo.", "identificador", "módulo 34", "identificador / grupo"),
        ("VIVIENDA", "Código de vivienda dentro del conglomerado.", "identificador", "módulo 34", "identificador"),
        ("HOGAR", "Código de hogar dentro de la vivienda.", "identificador", "módulo 34", "identificador"),
        ("UBIGEO", "Código de ubigeo de la vivienda.", "identificador", "módulo 34", "identificador"),
        ("departamento", "Departamento derivado de los dos primeros dígitos del ubigeo.", "categórica", "derivada de UBIGEO", "predictor"),
        ("dominio", "Dominio geográfico ENAHO (Costa, Sierra, Selva y Lima Metropolitana).", "categórica", "módulo 34 (DOMINIO)", "predictor"),
        ("estrato", "Estrato muestral ENAHO.", "categórica", "módulo 34", "predictor / diseño"),
        ("mes", "Mes de aplicación de la encuesta (1 a 12).", "categórica", "módulo 34", "predictor"),
        ("split", "Partición fija por conglomerado: entrenamiento (80 %) o prueba (20 %).", "categórica", "construida", "diseño"),
        ("factor_expansion", "Factor de expansión anual (FACTOR07); se usa solo para métricas ponderadas.", "numérica", "módulo 34", "diseño"),
        ("miembros", "Número de miembros del hogar (MIEPERHO).", "numérica", "módulo 34", "predictor"),
        ("personas_hogar", "Número de personas registradas en el hogar (TOTMIEHO).", "numérica", "módulo 34", "predictor / auxiliar"),
        ("perceptores", "Número de perceptores de ingresos del hogar (PERCEPHO).", "numérica", "módulo 34", "predictor"),
        ("ratio_perceptores", "Perceptores divididos entre miembros del hogar.", "numérica", "derivada", "predictor"),
        ("n_menores_15", "Número de miembros menores de 15 años.", "numérica", "módulo 02", "predictor"),
        ("n_adultos_65", "Número de miembros de 65 años o más.", "numérica", "módulo 02", "predictor"),
        ("n_15_64", "Número de miembros de 15 a 64 años.", "numérica", "módulo 02", "predictor"),
        ("n_mujeres", "Número de miembros mujeres.", "numérica", "módulo 02", "predictor"),
        ("edad_promedio", "Edad promedio de los miembros del hogar (años).", "numérica", "módulo 02", "predictor"),
        ("dependencia", "(menores de 15 + adultos de 65+) / personas de 15 a 64; faltante si no hay 15-64.", "numérica", "derivada", "predictor"),
        ("jefe_edad", "Edad del jefe de hogar (años).", "numérica", "módulo 02", "predictor"),
        ("jefe_mujer", "1 si el jefe de hogar es mujer; 0 si hombre.", "indicadora", "módulo 02", "predictor"),
        ("jefe_casado", "1 si el jefe está casado o convive; 0 en otro caso.", "indicadora", "módulo 02", "predictor"),
        ("jefe_nivel_educativo", "Nivel educativo del jefe (código P301A del módulo 05).", "categórica", "módulo 05", "predictor"),
        ("jefe_educ_anios", "Años de educación del jefe, mapeados desde P301A.", "numérica", "módulo 05", "predictor"),
        ("jefe_ocupado", "1 si el jefe está ocupado (OCU500=1); 0 en otro caso.", "indicadora", "módulo 05", "predictor"),
        ("n_ocupados", "Número de miembros ocupados.", "numérica", "módulo 05", "predictor"),
        ("tasa_ocupacion", "Ocupados / personas de 15 a 64; faltante si no hay 15-64.", "numérica", "derivada", "predictor"),
        ("share_educ_secundaria", "Proporción de personas de 14+ con educación secundaria o más (P301A>=6).", "numérica", "módulo 05", "predictor"),
        ("share_educ_superior", "Proporción de personas de 14+ con educación superior (P301A>=7).", "numérica", "módulo 05", "predictor"),
        ("educ_promedio_anios", "Años de educación promedio de las personas de 14+.", "numérica", "módulo 05", "predictor"),
        ("habitaciones", "Número de habitaciones de la vivienda (P104).", "numérica", "módulo 01", "predictor"),
        ("dormitorios", "Número de dormitorios de la vivienda (P104A).", "numérica", "módulo 01", "predictor"),
        ("hacinamiento", "Miembros del hogar / dormitorios (mínimo un dormitorio).", "numérica", "derivada", "predictor"),
        ("tipo_vivienda", "Tipo de vivienda (P101).", "categórica", "módulo 01", "predictor"),
        ("material_paredes", "Material predominante de las paredes (P102).", "categórica", "módulo 01", "predictor"),
        ("material_pisos", "Material predominante de los pisos (P103).", "categórica", "módulo 01", "predictor"),
        ("material_techo", "Material predominante del techo (P103A).", "categórica", "módulo 01", "predictor"),
        ("tenencia", "Tenencia de la vivienda (P105A).", "categórica", "módulo 01", "predictor"),
        ("fuente_agua", "Fuente de agua del hogar (P110).", "categórica", "módulo 01", "predictor"),
        ("servicio_higienico", "Servicio higiénico del hogar (P111A).", "categórica", "módulo 01", "predictor"),
        ("servicio_electrico", "Tipo de servicio eléctrico (P112A).", "categórica", "módulo 01", "predictor"),
        ("combustible", "Combustible usado para cocinar (P113A).", "categórica", "módulo 01", "predictor"),
        ("tiene_telefono_fijo", "1 si el hogar tiene teléfono fijo (P1141=1); 0 en otro caso.", "indicadora", "módulo 01", "predictor"),
        ("tiene_celular", "1 si el hogar tiene celular (P1142=1); 0 en otro caso.", "indicadora", "módulo 01", "predictor"),
        ("tiene_tv_cable", "1 si el hogar tiene TV cable (P1143=1); 0 en otro caso.", "indicadora", "módulo 01", "predictor"),
        ("tiene_internet", "1 si el hogar tiene internet (P1144=1); 0 en otro caso.", "indicadora", "módulo 01", "predictor"),
        ("nbi_total", "Suma de las cinco necesidades básicas insatisfechas (NBI1 a NBI5), de 0 a 5.", "numérica", "módulo 01", "predictor"),
        ("ingreso_anual_hogar", "Ingreso neto anual del hogar (INGHOG2D), en soles.", "numérica", "módulo 34", "predictor / auxiliar"),
        ("ingreso_pc_mes", "Ingreso neto mensual per cápita: INGHOG2D / 12 / MIEPERHO.", "numérica", "derivada", "predictor / auxiliar"),
        ("log_ingreso_pc", "log(ingreso_pc_mes), con piso en 1 para evitar log(0).", "numérica", "derivada", "predictor"),
        ("gasto_anual_hogar", "Gasto total bruto anual del hogar (GASHOG2D), en soles.", "numérica", "módulo 34", "auxiliar"),
        ("gasto_pc_mes", "Gasto total mensual per cápita: GASHOG2D / 12 / MIEPERHO.", "numérica", "derivada", "auxiliar"),
        ("log_gasto_pc", "Target: log(gasto_pc_mes), en logaritmos de soles por persona-mes.", "objetivo", "derivada", "target"),
    ],
    columns=["variable", "descripcion", "tipo", "fuente", "rol"],
)
assert len(diccionario) == len(columnas_salida), "El diccionario no cubre todas las columnas."
assert diccionario["variable"].is_unique, "Hay variables repetidas en el diccionario."
assert set(diccionario["variable"]) == set(columnas_salida), "El diccionario no coincide con la base."
diccionario.to_csv(DOCUMENTACION / "diccionario_variables.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------------------
# 10. Auditoría de limpieza y calidad
# ---------------------------------------------------------------------------
def contar_outliers_iqr(serie: pd.Series) -> int:
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((serie < q1 - 1.5 * iqr) | (serie > q3 + 1.5 * iqr)).sum())


faltantes_por_columna = (
    datos[columnas_salida]
    .isna()
    .mean()
    .mul(100)
    .round(2)
    .rename("pct_faltante")
    .rename_axis("variable")
    .reset_index()
)
faltantes_por_columna.to_csv(
    METRICAS / "faltantes_por_columna.csv", index=False, encoding="utf-8"
)

filas_con_faltantes = float(datos[columnas_salida].isna().any(axis=1).mean() * 100)
outliers_soles = contar_outliers_iqr(datos["gasto_pc_mes"])
outliers_log = contar_outliers_iqr(datos["log_gasto_pc"])
gasto_mayor_ingreso = float(
    (datos["gasto_anual_hogar"] > datos["ingreso_anual_hogar"]).mean() * 100
)

auditoria = pd.DataFrame(
    [
        ("Hogares en la sumaria", len(sumaria), "Registros de la base sumaria del módulo 34"),
        ("Hogares en la base final", len(datos), "No se descartaron filas"),
        ("Conglomerados", datos["CONGLOME"].nunique(), "Grupos usados en la partición"),
        ("Departamentos", datos["departamento"].nunique(), "Cobertura geográfica"),
        ("Duplicados de clave_hogar", int(datos["clave_hogar"].duplicated().sum()), "Llave CONGLOME-VIVIENDA-HOGAR"),
        ("Duplicados de fila completa", int(datos.duplicated().sum()), "Filas idénticas"),
        ("Target no positivo", int((datos["gasto_pc_mes"] <= 0).sum()), "gasto_pc_mes <= 0"),
        ("Hogares sin miembros", int((datos["miembros"] <= 0).sum()), "miembros <= 0"),
        ("Ingreso no positivo", int((datos["ingreso_pc_mes"] <= 0).sum()), "ingreso_pc_mes <= 0"),
        ("Filas con algún faltante (%)", round(filas_con_faltantes, 2), "Antes de imputar dentro del pipeline"),
        ("Faltante estructural dependencia (%)", round(float(datos["dependencia"].isna().mean() * 100), 2), "Hogares sin personas de 15 a 64"),
        ("Faltante estructural tasa_ocupacion (%)", round(float(datos["tasa_ocupacion"].isna().mean() * 100), 2), "Hogares sin personas de 15 a 64"),
        ("Outliers IQR en gasto_pc_mes (n)", outliers_soles, "Regla 1,5 IQR en soles; se conservan"),
        ("Outliers IQR en log_gasto_pc (n)", outliers_log, "Regla 1,5 IQR en log; se conservan"),
        ("Hogares que gastan más que su ingreso (%)", round(gasto_mayor_ingreso, 2), "Desahorro, transferencias o error de medición"),
        ("Target mínimo (S/)", round(float(datos["gasto_pc_mes"].min()), 2), "Gasto mensual per cápita"),
        ("Target máximo (S/)", round(float(datos["gasto_pc_mes"].max()), 2), "Gasto mensual per cápita"),
        ("Target media (S/)", round(float(datos["gasto_pc_mes"].mean()), 2), "Gasto mensual per cápita"),
        ("Target mediana (S/)", round(float(datos["gasto_pc_mes"].median()), 2), "Gasto mensual per cápita"),
        ("Columnas finales", len(columnas_salida), "Base de modelado"),
        ("Filas descartadas", 0, "La limpieza valida; no elimina hogares"),
    ],
    columns=["control", "valor", "detalle"],
)
auditoria.to_csv(
    METRICAS / "auditoria_limpieza.csv", index=False, encoding="utf-8"
)

# Criterios de atípicos: se declaran y se comparan; no se eliminan hogares.
q1_log, q3_log = datos["log_gasto_pc"].quantile([0.25, 0.75])
iqr_log = q3_log - q1_log
lim_inf_log, lim_sup_log = q1_log - 1.5 * iqr_log, q3_log + 1.5 * iqr_log

q1_sol, q3_sol = datos["gasto_pc_mes"].quantile([0.25, 0.75])
iqr_sol = q3_sol - q1_sol
lim_inf_sol, lim_sup_sol = q1_sol - 1.5 * iqr_sol, q3_sol + 1.5 * iqr_sol

p005 = float(datos["gasto_pc_mes"].quantile(0.005))
p995 = float(datos["gasto_pc_mes"].quantile(0.995))

criterios_atipicos = pd.DataFrame(
    [
        {
            "criterio": "IQR 1,5 en log_gasto_pc",
            "limite_inferior": lim_inf_log,
            "limite_superior": lim_sup_log,
            "n_bajos": int((datos["log_gasto_pc"] < lim_inf_log).sum()),
            "n_altos": int((datos["log_gasto_pc"] > lim_sup_log).sum()),
            "n_total": int(
                ((datos["log_gasto_pc"] < lim_inf_log)
                 | (datos["log_gasto_pc"] > lim_sup_log)).sum()
            ),
            "decision": "Criterio principal; se conservan y se prueba sensibilidad",
        },
        {
            "criterio": "IQR 1,5 en gasto_pc_mes (S/)",
            "limite_inferior": lim_inf_sol,
            "limite_superior": lim_sup_sol,
            "n_bajos": int((datos["gasto_pc_mes"] < lim_inf_sol).sum()),
            "n_altos": int((datos["gasto_pc_mes"] > lim_sup_sol).sum()),
            "n_total": int(
                ((datos["gasto_pc_mes"] < lim_inf_sol)
                 | (datos["gasto_pc_mes"] > lim_sup_sol)).sum()
            ),
            "decision": "Detecta la cola alta; se conservan",
        },
        {
            "criterio": "Percentiles 0,5 y 99,5 de gasto_pc_mes",
            "limite_inferior": p005,
            "limite_superior": p995,
            "n_bajos": int((datos["gasto_pc_mes"] < p005).sum()),
            "n_altos": int((datos["gasto_pc_mes"] > p995).sum()),
            "n_total": int(
                ((datos["gasto_pc_mes"] < p005)
                 | (datos["gasto_pc_mes"] > p995)).sum()
            ),
            "decision": "Chequeo no paramétrico; se conservan",
        },
        {
            "criterio": "Gasto per cápita < S/ 50",
            "limite_inferior": 50.0,
            "limite_superior": None,
            "n_bajos": int((datos["gasto_pc_mes"] < 50).sum()),
            "n_altos": 0,
            "n_total": int((datos["gasto_pc_mes"] < 50).sum()),
            "decision": "Bandera de revisión; no se elimina",
        },
        {
            "criterio": "Gasto per cápita < S/ 100",
            "limite_inferior": 100.0,
            "limite_superior": None,
            "n_bajos": int((datos["gasto_pc_mes"] < 100).sum()),
            "n_altos": 0,
            "n_total": int((datos["gasto_pc_mes"] < 100).sum()),
            "decision": "Bandera de revisión; no se elimina",
        },
    ]
)
criterios_atipicos.to_csv(
    METRICAS / "atipicos_criterios.csv", index=False, encoding="utf-8"
)

hash_base = hashlib.sha256(
    (PROC / "enaho_2023_hogares.csv").read_bytes()
).hexdigest()

manifiesto = {
    "fuente": "ENAHO 2023, INEI. Módulos 01, 02, 05 y 34 (sumaria 12g).",
    "unidad": "hogar",
    "target": "log(GASHOG2D / 12 / MIEPERHO)",
    "semilla": SEMILLA,
    "metodo_split": "Partición por conglomerado, estratificada por dominio",
    "unidad_split": "CONGLOME (conglomerado)",
    "estratificacion": "dominio_predominante del conglomerado",
    "no_divide_por": "hogar ni departamento; el dominio solo se usa para estratificar",
    "fraccion_prueba": FRACCION_PRUEBA,
    "filas": int(len(datos)),
    "columnas": len(columnas_salida),
    "hogares_por_split": {
        nombre: int(cantidad)
        for nombre, cantidad in datos["split"].value_counts().items()
    },
    "conglomerados_por_split": {
        "entrenamiento": int(len(entrenamiento_cg)),
        "prueba": int(len(prueba_cg)),
    },
    "balance_dominio": {
        split: {dominio: int(valor) for dominio, valor in fila.items()}
        for split, fila in balance_split.drop(columns="All").drop(index="All").to_dict().items()
    },
    "auditoria": {
        "duplicados_clave": int(datos["clave_hogar"].duplicated().sum()),
        "filas_con_faltantes_pct": round(filas_con_faltantes, 2),
        "outliers_iqr_soles": outliers_soles,
        "outliers_iqr_log": outliers_log,
        "gasto_mayor_ingreso_pct": round(gasto_mayor_ingreso, 2),
    },
    "atipicos": {
        "criterio_principal": "IQR 1,5 en log_gasto_pc",
        "iqr_log_bajos": int((datos["log_gasto_pc"] < lim_inf_log).sum()),
        "iqr_log_altos": int((datos["log_gasto_pc"] > lim_sup_log).sum()),
        "gasto_lt_50": int((datos["gasto_pc_mes"] < 50).sum()),
        "gasto_lt_100": int((datos["gasto_pc_mes"] < 100).sum()),
        "decision": "Se conservan; se reporta sensibilidad",
    },
    "target_resumen": {
        "media_log": float(datos["log_gasto_pc"].mean()),
        "sd_log": float(datos["log_gasto_pc"].std()),
        "min_log": float(datos["log_gasto_pc"].min()),
        "max_log": float(datos["log_gasto_pc"].max()),
    },
    "hash_sha256": hash_base,
}
(MANIFIESTOS / "split_manifest.json").write_text(
    json.dumps(manifiesto, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(f"Filas: {len(datos):,}")
print(datos["split"].value_counts().to_string())
print(f"Target: media={datos['log_gasto_pc'].mean():.4f}, sd={datos['log_gasto_pc'].std():.4f}")
print(f"Hash SHA-256: {hash_base}")
print(f"Guardado en {PROC / 'enaho_2023_hogares.csv'}")
