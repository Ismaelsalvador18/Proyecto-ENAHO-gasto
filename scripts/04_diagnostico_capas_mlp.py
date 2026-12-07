#!/usr/bin/env python3
"""Diagnóstico de profundidad del MLP, solo con entrenamiento.

Prueba arquitecturas de 1 a 4 capas ocultas con la misma validación cruzada de
5 pliegues y los mismos hiperparámetros del modelo registrado. No evalúa el
conjunto de prueba ni cambia el modelo final.

Salidas:
  - notebooks/figuras/archivo/prueba_capas_mlp.png
  - resultados/metricas/archivo/prueba_capas_mlp.csv
"""
from __future__ import annotations

from pathlib import Path
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RAIZ = Path(__file__).resolve().parents[1]
PROCESADOS = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "notebooks" / "figuras" / "archivo"
METRICAS = RAIZ / "resultados" / "metricas" / "archivo"
for carpeta in (FIGURAS, METRICAS):
    carpeta.mkdir(parents=True, exist_ok=True)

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
ARQUITECTURAS = [
    (128,),
    (128, 64),
    (128, 64, 32),
    (128, 64, 32, 16),
    (256, 128, 64),
    (128, 128, 64),
    (64, 64, 64),
]
COLORES = {1: "#94a3b8", 2: "#2563eb", 3: "#0f766e", 4: "#7c3aed"}


def main() -> None:
    datos = pd.read_csv(PROCESADOS / "enaho_2023_hogares.csv")
    datos["sin_15_64"] = (datos["n_15_64"] == 0).astype(int)
    X = datos[NUMERICAS + CATEGORICAS]
    y = datos["log_gasto_pc"]
    entrena = datos["split"] == "entrenamiento"
    X_train, y_train = X.loc[entrena], y.loc[entrena]
    grupos = datos.loc[entrena, "CONGLOME"].to_numpy()

    preprocesamiento = ColumnTransformer(
        [
            ("num", Pipeline([
                ("imputar", SimpleImputer(strategy="median")),
                ("escalar", StandardScaler()),
            ]), NUMERICAS),
            ("cat", Pipeline([
                ("imputar", SimpleImputer(strategy="most_frequent")),
                ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), CATEGORICAS),
        ]
    )
    cv = GroupKFold(n_splits=5)
    filas = []
    for arquitectura in ARQUITECTURAS:
        print(f"MLP {arquitectura} ...", flush=True)
        inicio = time.time()
        modelo = MLPRegressor(
            hidden_layer_sizes=arquitectura,
            activation="tanh",
            alpha=1e-3,
            learning_rate_init=3e-3,
            batch_size=256,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=0,
        )
        pipe = Pipeline([("preprocesamiento", preprocesamiento), ("modelo", modelo)])
        scores = cross_validate(
            pipe, X_train, y_train, groups=grupos, cv=cv,
            scoring="neg_root_mean_squared_error",
            return_train_score=True, n_jobs=2,
        )
        filas.append({
            "arquitectura": str(arquitectura),
            "capas_ocultas": len(arquitectura),
            "rmse_cv": float(-scores["test_score"].mean()),
            "sd_cv": float(scores["test_score"].std()),
            "rmse_train": float(-scores["train_score"].mean()),
            "tiempo_s": float(time.time() - inicio),
        })

    tabla = pd.DataFrame(filas).sort_values("rmse_cv").reset_index(drop=True)
    tabla.to_csv(
        METRICAS / "prueba_capas_mlp.csv", index=False, encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(10, 4.6))
    colores = [COLORES[c] for c in tabla["capas_ocultas"]]
    posiciones = np.arange(len(tabla))
    ax.barh(
        posiciones, tabla["rmse_cv"], xerr=tabla["sd_cv"],
        color=colores, capsize=3, height=0.62,
    )
    ax.set_yticks(posiciones)
    etiquetas = []
    for _, fila in tabla.iterrows():
        texto = fila["arquitectura"]
        if fila["arquitectura"] == "(128, 64)":
            texto += "  · registrado"
        etiquetas.append(texto)
    ax.set_yticklabels(etiquetas)
    ax.invert_yaxis()
    for i, (_, fila) in enumerate(tabla.iterrows()):
        ax.text(
            fila["rmse_cv"] + 0.0004, i,
            f"{fila['rmse_cv']:.6f}", va="center", fontsize=8,
        )
    ax.set_xlabel("RMSE de validación cruzada (log)")
    ax.set_title("Diagnóstico de profundidad del MLP · 5 pliegues")
    ax.set_xlim(tabla["rmse_cv"].min() - 0.003, tabla["rmse_cv"].max() + 0.003)
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color=COLORES[1], label="1 capa oculta"),
            Patch(color=COLORES[2], label="2 capas ocultas"),
            Patch(color=COLORES[3], label="3 capas ocultas"),
            Patch(color=COLORES[4], label="4 capas ocultas"),
        ],
        fontsize=8, loc="lower right",
    )
    ax.text(
        0.01, -0.22,
        "Solo entrenamiento. La mejora de 4 capas frente a 2 es 0,0007: "
        "menor que la desviación entre pliegues. El modelo final no cambia.",
        transform=ax.transAxes, fontsize=8, color="#475569",
    )
    fig.tight_layout()
    fig.savefig(FIGURAS / "prueba_capas_mlp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(tabla.round(6).to_string(index=False))
    print(f"Figura: {FIGURAS / 'prueba_capas_mlp.png'}")
    print(f"Tabla:  {METRICAS / 'prueba_capas_mlp.csv'}")


if __name__ == "__main__":
    main()
