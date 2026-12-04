#!/usr/bin/env python3
"""Descarga y descomprime los módulos de ENAHO 2023 usados en el proyecto.

Fuente: Instituto Nacional de Estadística e Informática (INEI), sistema de
microdatos. Encuesta Nacional de Hogares (ENAHO) 2023, metodología actualizada.

Uso:
    python scripts/01_descargar_enaho.py
    python scripts/01_descargar_enaho.py --force   # vuelve a descargar
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/CSV"
MODULOS = {
    "01": "Vivienda y hogar",
    "02": "Características de los miembros del hogar",
    "05": "Empleo e ingresos",
    "34": "Sumaria (variables calculadas)",
}


def descargar(url: str, destino: Path) -> None:
    print(f"Descargando {url}")
    peticion = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (proyecto academico ENAHO)"}
    )
    with urllib.request.urlopen(peticion, timeout=120) as respuesta:
        destino.write_bytes(respuesta.read())
    print(f"  -> {destino.name} ({destino.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Descargar aunque exista")
    args = parser.parse_args()

    for modulo, nombre in MODULOS.items():
        zip_path = RAW / f"906-Modulo{modulo}.zip"
        if zip_path.exists() and not args.force:
            print(f"Ya existe {zip_path.name}; se omite.")
        else:
            descargar(f"{BASE}/906-Modulo{modulo}.zip", zip_path)

        carpeta = RAW / f"906-Modulo{modulo}"
        if not carpeta.exists() or args.force:
            print(f"Descomprimiendo {zip_path.name}")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(RAW)

    esperados = [
        RAW / "906-Modulo01" / "Enaho01-2023-100.csv",
        RAW / "906-Modulo02" / "Enaho01-2023-200.csv",
        RAW / "906-Modulo05" / "Enaho01a-2023-500.csv",
        RAW / "906-Modulo34" / "Sumaria-2023-12g.csv",
    ]
    faltantes = [str(p) for p in esperados if not p.exists()]
    if faltantes:
        print("Faltan archivos:", *faltantes, sep="\n  ")
        return 1
    print("Descarga completa.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
