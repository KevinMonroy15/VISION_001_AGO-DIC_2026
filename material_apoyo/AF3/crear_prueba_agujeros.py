"""Entrada sintetica reproducible: tres huecos y una figura abierta."""
from pathlib import Path
import cv2
import numpy as np


def crear():
    imagen = np.zeros((300, 600), dtype=np.uint8)
    cv2.circle(imagen, (100, 140), 75, 255, -1)
    cv2.circle(imagen, (100, 140), 35, 0, -1)
    cv2.rectangle(imagen, (220, 50), (400, 240), 255, -1)
    cv2.circle(imagen, (265, 110), 22, 0, -1)
    cv2.rectangle(imagen, (320, 155), (370, 205), 0, -1)
    cv2.rectangle(imagen, (460, 60), (560, 240), 255, -1)
    cv2.rectangle(imagen, (480, 40), (540, 220), 0, -1)
    return imagen


if __name__ == "__main__":
    ruta = Path(__file__).resolve().parents[2] / "2132154_Amarrillo_N1_AF3/Agujeros/Prueba_agujeros.png"
    ok, datos = cv2.imencode(".png", crear())
    if not ok:
        raise OSError("No se pudo codificar la prueba")
    ruta.write_bytes(datos.tobytes())
    print(ruta)
