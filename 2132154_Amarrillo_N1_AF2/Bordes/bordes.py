"""AF2: bordes entre regiones en las ocho direcciones."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def detectar(etiquetas):
    if (etiquetas.ndim != 2 or etiquetas.size == 0
            or not np.issubdtype(etiquetas.dtype, np.integer)
            or np.any(etiquetas <= 0)):
        raise ValueError("Se requiere una matriz 2D no vacia con IDs enteros positivos")
    alto, ancho = etiquetas.shape
    bordes = np.zeros(etiquetas.shape, dtype=np.uint8)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == dj == 0:
                continue
            i0, i1 = max(0, -di), min(alto, alto - di)
            j0, j1 = max(0, -dj), min(ancho, ancho - dj)
            # Comparar IDs, no los colores utilizados para mostrar las regiones.
            distintos = etiquetas[i0:i1, j0:j1] != etiquetas[i0 + di:i1 + di, j0 + dj:j1 + dj]
            bordes[i0:i1, j0:j1][distintos] = 255
    return bordes


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etiquetas", nargs="?", type=Path,
                        default=carpeta.parent / "Vecindarios" / "resultados" / "etiquetas.npz")
    parser.add_argument("--salida", type=Path, default=carpeta / "resultados")
    args = parser.parse_args()
    try:
        with np.load(args.etiquetas, allow_pickle=False) as datos:
            bordes = detectar(datos["etiquetas"])
            umbral = int(datos["umbral"])
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"{error}. Ejecuta primero Vecindarios/vecindarios.py")
    salida = args.salida
    salida.mkdir(parents=True, exist_ok=True)
    correcto, png = cv2.imencode(".png", bordes)
    if not correcto:
        raise OSError("No se pudo codificar la imagen de bordes")
    (salida / "bordes.png").write_bytes(png.tobytes())
    reporte = (f"Entrada: {args.etiquetas.resolve()}\nUmbral de segmentacion: {umbral}\n"
               f"Pixeles de borde: {np.count_nonzero(bordes)}\n"
               "Blanco: toca otra region en alguna de las ocho direcciones. Negro: no la toca.\n"
               "Se marcan ambos lados de la frontera. El exterior no cuenta como otra region.\n")
    (salida / "reporte.txt").write_text(reporte, encoding="utf-8")
    print(reporte)
    print("Resultados:", salida)


if __name__ == "__main__":
    main()
