#!/usr/bin/env python3
"""Genera los insumos de figuras y casos a partir de las predicciones del notebook.

No reentrena modelos: lee las predicciones y métricas que deja
`notebooks/01_desarrollo.ipynb` y construye los archivos de análisis que se
usan después:

- notebooks/figuras/comparacion_predicciones_prueba.png
- notebooks/figuras/comparacion_predicciones_prueba_gauss.png
- notebooks/figuras/comparacion_predicciones_prueba_gauss_elipse.png
- notebooks/figuras/archivo/calibracion_por_decil_modelos.png
- notebooks/figuras/archivo/calibracion_por_100_grupos.png
- notebooks/figuras/archivo/errores_por_grupo_modelos.png
- resultados/predicciones/casos_prueba.csv

Entradas:
  - resultados/predicciones/predicciones_prueba.csv
  - resultados/metricas/evaluacion_prueba.csv
  - resultados/metricas/comparacion_modelos.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"
PREDICCIONES = RESULTADOS / "predicciones"
METRICAS = RESULTADOS / "metricas"
PROCESADOS = RAIZ / "data" / "processed"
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
    datos_grupo = pd.read_csv(PROCESADOS / "enaho_2023_hogares.csv", usecols=["clave_hogar", "log_ingreso_pc"])
    predicciones = predicciones.merge(datos_grupo, on="clave_hogar", how="left")
    evaluacion = pd.read_csv(METRICAS / "evaluacion_prueba.csv")
    comparacion = pd.read_csv(METRICAS / "comparacion_modelos.csv")

    if "real_soles" not in predicciones.columns:
        predicciones["real_soles"] = predicciones["gasto_pc_mes"]

    modelos = [m for m in comparacion["modelo"].tolist() if m in COLORES]
    metricas = evaluacion.set_index("modelo")

    # Figura: predicciones en prueba, un panel por modelo
    real_log = predicciones["real_log"].to_numpy()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True)
    for ax, nombre in zip(axes.ravel(), modelos):
        slug = SLUGS[nombre]
        pred = predicciones[f"pred_{slug}_log"].to_numpy()
        hb = ax.hexbin(real_log, pred, gridsize=38, bins="log", cmap="viridis", mincnt=1, norm=LogNorm(vmin=1, vmax=100))
        limites = [min(real_log.min(), pred.min()), max(real_log.max(), pred.max())]
        ax.plot(limites, limites, color="#b22222", linestyle="--", linewidth=1)
        fila = metricas.loc[nombre]
        ax.set_title(
            f"{nombre}\nRMSE {fila['rmse']:.4f} | R² {fila['r2']:.4f}",
            fontsize=9,
        )
        ax.set_xlabel("log(gasto real)")
        ax.set_ylabel("log(gasto predicho)")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(modelos):]:
        ax.set_visible(False)
    cax = fig.add_axes([0.91, 0.15, 0.015, 0.70])
    fig.colorbar(hb, cax=cax, ticks=[1, 10, 100], label="Hogares por hexágono (log)")
    fig.suptitle("Predicciones en prueba: los cinco modelos", y=1.01)
    fig.subplots_adjust(left=0.06, right=0.88, top=0.90, bottom=0.07, hspace=0.38, wspace=0.18)
    fig.savefig(
        FIGURAS / "comparacion_predicciones_prueba.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(fig)

    # Figura: representación gaussiana (KDE) de las predicciones en prueba
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True)
    for ax, nombre in zip(axes.ravel(), modelos):
        slug = SLUGS[nombre]
        pred = predicciones[f"pred_{slug}_log"].to_numpy()
        hb = ax.hexbin(real_log, pred, gridsize=38, bins="log", cmap="viridis", mincnt=1, norm=LogNorm(vmin=1, vmax=100))
        xy = np.vstack([real_log, pred])
        kde = gaussian_kde(xy)
        x_min, x_max = real_log.min(), real_log.max()
        y_min, y_max = pred.min(), pred.max()
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 80),
            np.linspace(y_min, y_max, 80),
        )
        zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        ax.contour(
            xx, yy, zz,
            levels=np.percentile(zz, [50, 75, 90, 95]),
            colors="white", linewidths=0.8, alpha=0.9,
        )
        limites = [min(x_min, y_min), max(x_max, y_max)]
        ax.plot(limites, limites, color="#b22222", linestyle="--", linewidth=1)
        fila = metricas.loc[nombre]
        ax.set_title(
            f"{nombre}\nRMSE {fila['rmse']:.4f} | R² {fila['r2']:.4f}",
            fontsize=9,
        )
        ax.set_xlabel("log(gasto real)")
        ax.set_ylabel("log(gasto predicho)")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(modelos):]:
        ax.set_visible(False)
    cax = fig.add_axes([0.91, 0.15, 0.015, 0.70])
    fig.colorbar(hb, cax=cax, ticks=[1, 10, 100], label="Hogares por hexágono (log)")
    fig.suptitle("Predicciones en prueba con KDE gaussiano", y=1.01)
    fig.subplots_adjust(left=0.06, right=0.88, top=0.90, bottom=0.07, hspace=0.38, wspace=0.18)
    fig.savefig(
        FIGURAS / "comparacion_predicciones_prueba_gauss.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(fig)

    # Figura: modelo gaussiano bivariado (elipses 1σ/2σ)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True, sharey=True)
    for ax, nombre in zip(axes.ravel(), modelos):
        slug = SLUGS[nombre]
        pred = predicciones[f"pred_{slug}_log"].to_numpy()
        mu = np.array([real_log.mean(), pred.mean()])
        cov = np.cov(real_log, pred)
        vals, vecs = np.linalg.eigh(cov)
        orden = vals.argsort()[::-1]
        vals, vecs = vals[orden], vecs[:, orden]
        angulo = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        ax.scatter(real_log, pred, s=4, alpha=0.12, color="#0f766e", rasterized=True)
        ax.plot([real_log.min(), real_log.max()], [real_log.min(), real_log.max()],
                color="#b22222", linestyle="--", linewidth=1)
        for k, color in [(1, "#dc2626"), (2, "#7c3aed")]:
            ancho = 2 * np.sqrt(vals[0]) * k
            alto = 2 * np.sqrt(vals[1]) * k
            ax.add_patch(Ellipse(mu, ancho, alto, angle=angulo, fill=False,
                                 edgecolor=color, linewidth=1.4, label=f"{k}σ"))
        ax.scatter([mu[0]], [mu[1]], marker="x", s=45, color="#0b1f33", zorder=4)
        fila = metricas.loc[nombre]
        ax.set_title(
            f"{nombre}\nRMSE {fila['rmse']:.4f} | R² {fila['r2']:.4f}",
            fontsize=9,
        )
        ax.set_xlabel("log(gasto real)")
        ax.set_ylabel("log(gasto predicho)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    for ax in axes.ravel()[len(modelos):]:
        ax.set_visible(False)
    fig.suptitle("Modelo gaussiano bivariado: elipses 1σ y 2σ", y=1.01)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.07, hspace=0.38, wspace=0.18)
    fig.savefig(FIGURAS / "comparacion_predicciones_prueba_gauss_elipse.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figura: calibración por deciles de gasto real (prueba)
    fig = plt.figure(figsize=(13, 5.5))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.2)
    for i, nombre in enumerate(modelos):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        slug = SLUGS[nombre]
        pred = predicciones[f"pred_{slug}_log"].to_numpy()
        deciles = pd.qcut(predicciones["real_log"], 10, labels=False, duplicates="drop")
        tabla = (
            pd.DataFrame({"real": predicciones["real_log"], "pred": pred, "dec": deciles})
            .groupby("dec", as_index=False)
            .mean()
        )
        ax.plot(tabla["dec"] + 1, tabla["real"], color=COLOR_REAL,
                marker="o", markersize=3, linewidth=2, label="Real")
        ax.plot(tabla["dec"] + 1, tabla["pred"], color=COLORES[nombre],
                marker="o", markersize=3, linewidth=1.6, label=nombre)
        fila = metricas.loc[nombre]
        ax.set_title(
            f"{nombre} · RMSE {fila['rmse']:.4f} · R² {fila['r2']:.3f}",
            fontsize=9, color=COLORES[nombre], fontweight="bold",
        )
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Decil de gasto real", fontsize=8)
        ax.set_ylabel("log(gasto) medio", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")

    ax = fig.add_subplot(gs[1, 2])
    orden = modelos
    valores = [metricas.loc[nombre, "rmse"] for nombre in orden]
    ax.barh(orden, valores, color=[COLORES[n] for n in orden], height=0.62)
    ax.invert_yaxis()
    ax.set_xlim(0, max(valores) * 1.25)
    for i, valor in enumerate(valores):
        ax.text(valor + 0.005, i, f"{valor:.4f}", va="center", fontsize=7)
    ax.set_title("RMSE en prueba", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("RMSE (log)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Calibración por deciles de gasto real · prueba", y=1.01)
    fig.savefig(ARCHIVO / "calibracion_por_decil_modelos.png", bbox_inches="tight")
    plt.close(fig)

    # Figura: calibración por 100 grupos (percentiles) de gasto real
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.22)
    ax_bias = fig.add_subplot(gs[1, 2])
    for i, nombre in enumerate(modelos):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        slug = SLUGS[nombre]
        pred = predicciones[f"pred_{slug}_log"].to_numpy()
        grupos = pd.qcut(predicciones["real_log"], 100, labels=False, duplicates="drop")
        tabla = (
            pd.DataFrame({"real": predicciones["real_log"], "pred": pred, "grupo": grupos})
            .groupby("grupo", as_index=False)
            .mean()
        )
        x = tabla["grupo"] + 1
        ax.plot(x, tabla["real"], color=COLOR_REAL, linewidth=1.8, label="Real")
        ax.plot(x, tabla["pred"], color=COLORES[nombre], linewidth=1.4, label=nombre)
        fila = metricas.loc[nombre]
        ax.set_title(
            f"{nombre} · RMSE {fila['rmse']:.4f} · R² {fila['r2']:.3f}",
            fontsize=9, color=COLORES[nombre], fontweight="bold",
        )
        ax.set_xlim(0, 101)
        ax.set_xlabel("Percentil de gasto real", fontsize=8)
        ax.set_ylabel("log(gasto) medio", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
        ax_bias.plot(
            x, tabla["pred"] - tabla["real"],
            color=COLORES[nombre], linewidth=1.2, label=nombre,
        )

    ax_bias.axhline(0, color=COLOR_REAL, linestyle="--", linewidth=1)
    ax_bias.set_xlim(0, 101)
    ax_bias.set_xlabel("Percentil de gasto real", fontsize=8)
    ax_bias.set_ylabel("Predicho − real (log)", fontsize=8)
    ax_bias.set_title("Sesgo por percentil", fontsize=9.5, fontweight="bold")
    ax_bias.tick_params(labelsize=7)
    ax_bias.grid(alpha=0.3)
    ax_bias.legend(fontsize=6, loc="lower left")

    fig.suptitle("Calibración por 100 grupos de gasto real · prueba", y=1.01)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08)
    fig.savefig(ARCHIVO / "calibracion_por_100_grupos.png", bbox_inches="tight")
    plt.close(fig)

    # Figura: RMSE por dominio y por quintil de ingreso, para los cinco modelos
    predicciones["quintil_ingreso"] = pd.qcut(
        predicciones["log_ingreso_pc"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]
    )

    def tabla_rmse(grupo):
        filas = []
        for nombre in modelos:
            slug = SLUGS[nombre]
            for clave, sub in predicciones.groupby(grupo, observed=True):
                filas.append({
                    "modelo": nombre,
                    grupo: clave,
                    "rmse": float(np.sqrt(np.mean(
                        (sub["real_log"] - sub[f"pred_{slug}_log"]) ** 2
                    ))),
                })
        return pd.DataFrame(filas).pivot(index="modelo", columns=grupo, values="rmse")

    tabla_dominio = tabla_rmse("dominio")
    tabla_quintil = tabla_rmse("quintil_ingreso")
    cortos = {"Regresión Lineal": "OLS", "Árbol de Decisión": "Árbol"}
    tabla_dominio = tabla_dominio.rename(index=cortos)
    tabla_quintil = tabla_quintil.rename(index=cortos)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    fig.subplots_adjust(left=0.10, right=0.98, wspace=0.60)
    sns.heatmap(tabla_dominio, annot=True, fmt=".3f", cmap="viridis_r",
                ax=axes[0], cbar_kws={"label": "RMSE (log)", "pad": 0.02})
    axes[0].set_title("RMSE por dominio · prueba")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    sns.heatmap(tabla_quintil, annot=True, fmt=".3f", cmap="viridis_r",
                ax=axes[1], yticklabels=False,
                cbar_kws={"label": "RMSE (log)", "pad": 0.02})
    axes[1].set_title("RMSE por quintil de ingreso · prueba")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    fig.suptitle("Errores por grupo: dominio y nivel de ingreso", y=1.02)
    fig.tight_layout()
    fig.savefig(ARCHIVO / "errores_por_grupo_modelos.png", bbox_inches="tight")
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
    print(f"Figura: {FIGURAS / 'comparacion_predicciones_prueba.png'}")
    print(f"Gauss:  {FIGURAS / 'comparacion_predicciones_prueba_gauss.png'}")
    print(f"Elipse: {FIGURAS / 'comparacion_predicciones_prueba_gauss_elipse.png'}")
    print(f"Calib.: {ARCHIVO / 'calibracion_por_decil_modelos.png'}")
    print(f"100 gr.: {ARCHIVO / 'calibracion_por_100_grupos.png'}")
    print(f"Grupos: {ARCHIVO / 'errores_por_grupo_modelos.png'}")
    print(f"Casos:  {PREDICCIONES / 'casos_prueba.csv'}")
    print(casos.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
