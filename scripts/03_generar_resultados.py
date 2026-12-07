#!/usr/bin/env python3
"""Genera los insumos de figuras y casos a partir de las predicciones del notebook.

No reentrena modelos: lee las predicciones y métricas que deja
`notebooks/01_desarrollo.ipynb` y construye los archivos de análisis que se
usan después:

- notebooks/figuras/archivo/real_vs_predicho_prueba.png
- resultados/predicciones/casos_prueba.csv

Entradas:
  - resultados/predicciones/predicciones_prueba.csv
  - resultados/metricas/evaluacion_prueba.csv
  - resultados/metricas/comparacion_modelos.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"
PREDICCIONES = RESULTADOS / "predicciones"
METRICAS = RESULTADOS / "metricas"
FIGURAS = RAIZ / "notebooks" / "figuras"
ARCHIVO = FIGURAS / "archivo"
ARCHIVO.mkdir(parents=True, exist_ok=True)

COLORES = {
    "Regresión Lineal": "#2563eb",
    "KNN": "#d97706",
    "MLP": "#7c3aed",
    "Árbol de Decisión": "#dc2626",
    "SVR": "#0f766e",
}
SLUGS = {
    "Regresión Lineal": "ols",
    "KNN": "knn",
    "MLP": "mlp",
    "Árbol de Decisión": "dtr",
    "SVR": "svr",
}
COLOR_REAL = "#0b1f33"


def main() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "font.size": 9,
    })

    predicciones = pd.read_csv(PREDICCIONES / "predicciones_prueba.csv")
    evaluacion = pd.read_csv(METRICAS / "evaluacion_prueba.csv")
    comparacion = pd.read_csv(METRICAS / "comparacion_modelos.csv")

    if "real_soles" not in predicciones.columns:
        predicciones["real_soles"] = predicciones["gasto_pc_mes"]

    modelos = [m for m in comparacion["modelo"].tolist() if m in COLORES]
    metricas = evaluacion.set_index("modelo")

    # Figura: los cinco modelos sobre los mismos 60 hogares de prueba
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
    for i, nombre in enumerate(modelos):
        ax = fig.add_subplot(gs[i // 3, i % 3], sharey=primero)
        if primero is None:
            primero = ax
        slug = SLUGS[nombre]
        pred = muestra_df[f"pred_{slug}_log"].to_numpy()
        fila = metricas.loc[nombre]
        ax.plot(x, real, color=COLOR_REAL, linewidth=2.4, label="Real", zorder=3)
        ax.plot(
            x, pred, color=COLORES[nombre], linewidth=1.6,
            marker="o", markersize=2.2, label=nombre, zorder=2,
        )
        ax.set_title(
            f"{nombre} · RMSE {fila['rmse']:.4f} · R² {fila['r2']:.3f}",
            fontsize=9.5, color=COLORES[nombre], fontweight="bold",
        )
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.set_xticks([])
        if i % 3 == 0:
            ax.set_ylabel("log(gasto per cápita)", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")

    ax = fig.add_subplot(gs[1, 2])
    orden = modelos
    valores = [metricas.loc[nombre, "rmse"] for nombre in orden]
    ax.barh(orden, valores, color=[COLORES[n] for n in orden], height=0.62)
    ax.invert_yaxis()
    ax.set_xlim(0, max(valores) * 1.25)
    for i, valor in enumerate(valores):
        ax.text(valor + 0.005, i, f"{valor:.4f}", va="center", fontsize=7)
    ax.set_title(f"RMSE en los {len(predicciones):,} hogares de prueba", fontsize=9.5,
                 fontweight="bold")
    ax.set_xlabel("RMSE (log)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Los cinco modelos sobre los mismos 60 hogares de prueba", y=1.01)
    fig.savefig(ARCHIVO / "real_vs_predicho_prueba.png", bbox_inches="tight")
    plt.close(fig)

    # Casos individuales: 8 hogares al azar, con el error de cada modelo
    crudos = predicciones.sample(8, random_state=42).sort_values("real_soles")
    casos = pd.DataFrame({
        "clave_hogar": crudos["clave_hogar"].to_numpy(),
        "dominio": crudos["dominio"].to_numpy(),
        "real_soles": crudos["real_soles"].to_numpy(),
    })
    for nombre in modelos:
        slug = SLUGS[nombre]
        casos[f"pred_{slug}_soles"] = crudos[f"pred_{slug}_soles"].to_numpy()
        casos[f"error_{slug}_pct"] = crudos[f"error_{slug}_pct"].to_numpy()

    columnas_error = [f"error_{SLUGS[nombre]}_pct" for nombre in modelos]
    casos["mejor_modelo"] = (
        casos[columnas_error].idxmin(axis=1)
        .str.replace("error_", "", regex=False)
        .str.replace("_pct", "", regex=False)
    )
    casos["mejor_error_pct"] = casos[columnas_error].min(axis=1)
    casos.to_csv(PREDICCIONES / "casos_prueba.csv", index=False, encoding="utf-8")

    print(f"Modelos: {', '.join(modelos)}")
    print(f"Hogares de prueba: {len(predicciones):,}")
    print(f"Figura: {ARCHIVO / 'real_vs_predicho_prueba.png'}")
    print(f"Casos:  {PREDICCIONES / 'casos_prueba.csv'}")
    print(casos.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
