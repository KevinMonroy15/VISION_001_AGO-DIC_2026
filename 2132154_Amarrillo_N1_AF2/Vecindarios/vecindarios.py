"""AF2: regiones con referencia fija, umbral ajustable y ocho vecinos."""
import argparse
import csv
import heapq
from pathlib import Path
import cv2
import numpy as np


def segmentar(imagen, umbral=10):
    if imagen.ndim != 2 or imagen.size == 0 or imagen.dtype != np.uint8:
        raise ValueError("Se requiere una imagen no vacia en grises de 8 bits")
    if not isinstance(umbral, int) or not 0 <= umbral <= 255:
        raise ValueError("El umbral debe ser un entero entre 0 y 255")
    alto, ancho = imagen.shape
    etiquetas = np.zeros(imagen.shape, dtype=np.int32)
    habilitados = np.zeros(imagen.shape, dtype=np.int32)
    regiones = []
    for fila in range(alto):
        for columna in range(ancho):
            if etiquetas[fila, columna]:
                continue
            numero = len(regiones) + 1
            referencia = int(imagen[fila, columna])
            pendientes = [(fila, columna)]
            habilitados[fila, columna] = numero
            cantidad = 0
            while pendientes:
                # Prioridad por fila y columna, no por orden de habilitacion.
                i, j = heapq.heappop(pendientes)
                if abs(int(imagen[i, j]) - referencia) > umbral:
                    continue
                etiquetas[i, j] = numero
                cantidad += 1
                for ni in range(max(0, i - 1), min(alto, i + 2)):
                    for nj in range(max(0, j - 1), min(ancho, j + 2)):
                        if etiquetas[ni, nj] == 0 and habilitados[ni, nj] != numero:
                            # Ser candidato no implica pertenecer ni habilitar mas vecinos.
                            habilitados[ni, nj] = numero
                            heapq.heappush(pendientes, (ni, nj))
            regiones.append((numero, fila, columna, referencia, cantidad))
    return etiquetas, regiones


def colorear(etiquetas):
    if int(etiquetas.max()) > 16777215:
        raise ValueError("No hay suficientes colores RGB unicos para tantas regiones")
    # Multiplicador impar: IDs distintos producen colores distintos en 24 bits.
    codigos = (etiquetas.astype(np.uint64) * 0x9E3779) & 0xFFFFFF
    return np.stack((codigos & 255, (codigos >> 8) & 255, (codigos >> 16) & 255), axis=-1).astype(np.uint8)


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", nargs="?", type=Path, default=carpeta / "Carro_grises.png")
    parser.add_argument("--umbral", type=int, default=10)
    parser.add_argument("--salida", type=Path, default=carpeta / "resultados")
    args = parser.parse_args()
    try:
        datos = args.imagen.read_bytes()
        if not datos:
            raise ValueError("La imagen esta vacia")
        imagen = cv2.imdecode(np.frombuffer(datos, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if imagen is None:
            raise ValueError("No se pudo decodificar la imagen")
        etiquetas, regiones = segmentar(imagen, args.umbral)
        colores = colorear(etiquetas)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    salida = args.salida
    salida.mkdir(parents=True, exist_ok=True)
    correcto, png = cv2.imencode(".png", colores)
    if not correcto:
        raise OSError("No se pudo codificar la imagen de vecindarios")
    (salida / "vecindarios.png").write_bytes(png.tobytes())
    np.savez_compressed(salida / "etiquetas.npz", etiquetas=etiquetas, umbral=args.umbral)
    with (salida / "regiones.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["vecindario", "fila_semilla", "columna_semilla", "intensidad_referencia", "pixeles"])
        escritor.writerows(regiones)
    reporte = (f"Entrada: {args.imagen.resolve()}\nDimensiones: {imagen.shape}\n"
               f"Umbral: {args.umbral}, rango inclusivo respecto a la semilla\n"
               f"Total de vecindarios: {len(regiones)}\nPixeles asignados: {sum(r[4] for r in regiones)}\n"
               "Conectividad: 8. Semillas y candidatos ordenados por fila y columna.\n")
    (salida / "reporte.txt").write_text(reporte, encoding="utf-8")
    print(reporte)
    print("Resultados:", salida)


if __name__ == "__main__":
    main()
