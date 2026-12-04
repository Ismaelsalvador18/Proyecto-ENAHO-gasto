"""Genera las tablas, predicciones y figuras de resultados del proyecto.

Requiere que `data/processed/enaho_2023_hogares.csv` y
`resultados/metricas/comparacion_modelos.csv` existan. Entrena los cinco
modelos finales con sus mejores hiperparámetros, predice la prueba y guarda:

- resultados/predicciones/predicciones_prueba.csv
- resultados/predicciones/casos_prueba.csv
- notebooks/figuras/real_vs_predicho_prueba.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

RAIZ = Path(__file__).resolve().parents[1]
PROCESADOS = RAIZ / "data" / "processed"
RESULTADOS = RAIZ / "resultados"
METRICAS = RESULTADOS / "metricas"
PREDICCIONES = RESULTADOS / "predicciones"
for carpeta in (METRICAS, PREDICCIONES):
    carpeta.mkdir(parents=True, exist_ok=True)
FIGURAS = RAIZ / "notebooks" / "figuras"

NUMERICAS = [
    "miembros", "perceptores", "ratio_perceptores", "n_menores_15",
    "n_adultos_65", "n_15_64", "n_mujeres", "edad_promedio", "dependencia",
    "jefe_edad", "jefe_mujer", "jefe_casado", "jefe_educ_anios", "jefe_ocupado",
    "n_ocupados", "tasa_ocupacion", "share_educ_secundaria",
    "share_educ_superior", "educ_promedio_anios", "habitaciones", "dormitorios",
    "hacinamiento", "tiene_telefono_fijo", "tiene_celular", "tiene_tv_cable",
    "tiene_internet", "nbi_total", "log_ingreso_pc", "sin_15_64",
]
CATEGORICAS = [
    "dominio", "departamento", "mes", "estrato", "tipo_vivienda",
    "material_paredes", "material_pisos", "material_techo", "tenencia",
    "fuente_agua", "servicio_higienico", "servicio_electrico", "combustible",
    "jefe_nivel_educativo",
]

# Un color distinto y visible por modelo, usado en todas las figuras.
COLORES = {
    "OLS": "#2563eb",
    "KNNR": "#d97706",
    "ANNR": "#7c3aed",
    "DTR": "#dc2626",
    "SVMR": "#0f766e",
}
COLOR_REAL = "#0b1f33"


def preprocesador(escalar: bool) -> ColumnTransformer:
    numerico = (
        Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ])
        if escalar
        else SimpleImputer(strategy="median")
    )
    return ColumnTransformer([
        ("num", numerico, NUMERICAS),
        ("cat", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
    ])


def parametros(nombre: str) -> dict:
    tabla = pd.read_csv(METRICAS / "comparacion_modelos.csv")
    fila = tabla.loc[tabla["modelo"] == nombre, "mejores_parametros"].iloc[0]
    crudos = json.loads(fila)
    return {clave.replace("modelo__", ""): valor for clave, valor in crudos.items()}


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 10, "axes.labelsize": 9})

    datos = pd.read_csv(PROCESADOS / "enaho_2023_hogares.csv")
    datos["sin_15_64"] = (datos["n_15_64"] == 0).astype(int)
    X = datos[NUMERICAS + CATEGORICAS]
    y = datos["log_gasto_pc"]
    entrena = datos["split"].isin(["desarrollo", "validacion"])
    prueba = datos["split"] == "prueba"

    modelos = {
        "OLS": (preprocesador(True), LinearRegression()),
        "KNNR": (
            preprocesador(True),
            KNeighborsRegressor(n_jobs=-1, **parametros("KNNR")),
        ),
        "ANNR": (
            preprocesador(True),
            MLPRegressor(
                max_iter=400, early_stopping=True, n_iter_no_change=20,
                random_state=0, **parametros("ANNR"),
            ),
        ),
        "DTR": (
            preprocesador(False),
            DecisionTreeRegressor(random_state=0, **parametros("DTR")),
        ),
        "SVMR": (
            preprocesador(True),
            SVR(
                kernel="rbf", cache_size=2000, max_iter=50000,
                **parametros("SVMR"),
            ),
        ),
    }

    predicciones = pd.DataFrame({
        "indice": datos.loc[prueba].index,
        "conglome": datos.loc[prueba, "CONGLOME"].to_numpy(),
        "dominio": datos.loc[prueba, "dominio"].to_numpy(),
        "real_log": y.loc[prueba].to_numpy(),
        "real_soles": datos.loc[prueba, "gasto_pc_mes"].to_numpy(),
    })

    for nombre, (pre, modelo) in modelos.items():
        print(f"Ajustando {nombre}...", flush=True)
        pipe = Pipeline([("preprocesamiento", pre), ("modelo", modelo)])
        pipe.fit(X.loc[entrena], y.loc[entrena])
        pred_log = pipe.predict(X.loc[prueba])
        predicciones[f"pred_{nombre}_log"] = pred_log
        predicciones[f"pred_{nombre}_soles"] = np.exp(pred_log)
        predicciones[f"error_{nombre}_soles"] = (
            predicciones[f"pred_{nombre}_soles"] - predicciones["real_soles"]
        )
        predicciones[f"error_{nombre}_pct"] = (
            predicciones[f"error_{nombre}_soles"].abs()
            / predicciones["real_soles"]
            * 100
        )
        print(
            f"  RMSE {mean_squared_error(predicciones['real_log'], pred_log) ** 0.5:.4f} "
            f"| MAE {mean_absolute_error(predicciones['real_log'], pred_log):.4f} "
            f"| R2 {r2_score(predicciones['real_log'], pred_log):.4f}",
            flush=True,
        )

    predicciones.to_csv(
        PREDICCIONES / "predicciones_prueba.csv", index=False, encoding="utf-8"
    )

    # Figura 1: los cinco modelos sobre la misma muestra de 60 hogares
    rng = np.random.default_rng(42)
    muestra = rng.choice(len(predicciones), size=60, replace=False)
    muestra_df = (
        predicciones.iloc[muestra]
        .sort_values("real_log")
        .reset_index(drop=True)
    )
    x = np.arange(len(muestra_df))
    real = muestra_df["real_log"].to_numpy()

    fig = plt.figure(figsize=(13, 5.5))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.16)
    primero = None
    rmse_modelos = {}
    for i, nombre in enumerate(modelos):
        ax = fig.add_subplot(gs[i // 3, i % 3], sharey=primero)
        if primero is None:
            primero = ax
        pred = muestra_df[f"pred_{nombre}_log"].to_numpy()
        rmse = mean_squared_error(
            predicciones["real_log"], predicciones[f"pred_{nombre}_log"]
        ) ** 0.5
        r2 = r2_score(
            predicciones["real_log"], predicciones[f"pred_{nombre}_log"]
        )
        rmse_modelos[nombre] = rmse
        ax.plot(x, real, color=COLOR_REAL, linewidth=2.4, label="Real", zorder=3)
        ax.plot(
            x, pred, color=COLORES[nombre], linewidth=1.6,
            marker="o", markersize=2.2, label=nombre, zorder=2,
        )
        ax.set_title(
            f"{nombre} · RMSE {rmse:.4f} · R² {r2:.3f}",
            fontsize=9.5, color=COLORES[nombre], fontweight="bold",
        )
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        if i % 3 == 0:
            ax.set_ylabel("log(gasto per cápita)", fontsize=8)
        if i // 3 == 1:
            ax.set_xlabel("Hogares ordenados por gasto real", fontsize=8)
    primero.set_ylim(3.2, 9.6)

    ax = fig.add_subplot(gs[1, 2])
    orden = sorted(rmse_modelos, key=rmse_modelos.get)
    valores = [rmse_modelos[n] for n in orden]
    ax.barh(orden, valores, color=[COLORES[n] for n in orden], height=0.62)
    ax.invert_yaxis()
    ax.set_xlim(0, max(valores) * 1.22)
    for i, valor in enumerate(valores):
        ax.text(valor + 0.006, i, f"{valor:.4f}", va="center", fontsize=7)
    ax.set_title("RMSE en los 5 091 hogares de prueba", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("RMSE (log)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", alpha=0.3)

    fig.savefig(FIGURAS / "real_vs_predicho_prueba.png", bbox_inches="tight")
    plt.close(fig)

    # Tabla de casos individuales: 8 hogares al azar (semilla 7), los 5 modelos
    rng_casos = np.random.default_rng(7)
    elegidos = rng_casos.choice(len(predicciones), size=8, replace=False)
    crudos = predicciones.iloc[elegidos].sort_values("real_soles")
    casos = pd.DataFrame({
        "hogar": crudos["indice"].to_numpy(),
        "dominio": crudos["dominio"].to_numpy(),
        "real_soles": crudos["real_soles"].to_numpy(),
    })
    for nombre in modelos:
        casos[f"pred_{nombre}_soles"] = crudos[f"pred_{nombre}_soles"].to_numpy()
        casos[f"error_{nombre}_pct"] = crudos[f"error_{nombre}_pct"].to_numpy()
    columnas_error = [f"error_{nombre}_pct" for nombre in modelos]
    casos["mejor_modelo"] = (
        casos[columnas_error].idxmin(axis=1)
        .str.replace("error_", "", regex=False)
        .str.replace("_pct", "", regex=False)
    )
    casos["mejor_error_pct"] = casos[columnas_error].min(axis=1)
    casos.to_csv(PREDICCIONES / "casos_prueba.csv", index=False, encoding="utf-8")
    print(casos.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
