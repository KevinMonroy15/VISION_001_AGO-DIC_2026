"""Entrada/salida comun de las actividades AF3."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np


def argumentos(descripcion, imagen, salida):
    parser = argparse.ArgumentParser(description=descripcion)
    parser.add_argument("imagen", nargs="?", type=Path, default=imagen)
    parser.add_argument("--salida", type=Path, default=salida)
    return parser


def leer(ruta, max_lado=960):
    datos = ruta.read_bytes()
    if not datos:
        raise ValueError("Archivo de imagen vacio")
    original = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"No se pudo leer {ruta}")
    h, w = original.shape[:2]
    escala = min(1, max_lado / max(h, w))
    imagen = cv2.resize(original, (round(w * escala), round(h * escala)), interpolation=cv2.INTER_AREA) if escala < 1 else original.copy()
    return imagen, dict(entrada=str(ruta.resolve()), dimensiones_originales=[h, w],
                       dimensiones_procesadas=list(imagen.shape[:2]),
                       coordenadas="x=columna, y=fila, base cero en entrada.png")


def png(ruta, imagen):
    ok, datos = cv2.imencode(".png", imagen)
    if not ok:
        raise OSError(f"No se pudo codificar {ruta}")
    ruta.write_bytes(datos.tobytes())


def resultados(salida, entrada, marcada, filas, campos, reporte):
    salida.mkdir(parents=True, exist_ok=True)
    png(salida / "entrada.png", entrada)
    png(salida / "detecciones.png", marcada)
    with (salida / "detecciones.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)
    reporte["detecciones"] = len(filas)
    (salida / "reporte.json").write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reporte, indent=2, ensure_ascii=False))


def bordes(imagen):
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    suave = cv2.GaussianBlur(gris, (5, 5), 1)
    return suave, cv2.Canny(suave, 60, 120, L2gradient=True)
