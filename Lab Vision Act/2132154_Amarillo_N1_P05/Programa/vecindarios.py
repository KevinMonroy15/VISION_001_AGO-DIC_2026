"""Vecindarios por crecimiento con referencia fija y conectividad ocho."""
import heapq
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



