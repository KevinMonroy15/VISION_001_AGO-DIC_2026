"""Actividad 15: filtro de orden de rango 3 x 3."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la escala de grises: {ruta}")

alto, ancho = imagen.shape

rango = 3
if not isinstance(rango, int) or not 1 <= rango <= 9:
    raise ValueError("El rango debe ser un entero de 1 a 9")

resultado = imagen.copy()
for i in range(1, alto - 1):
    for j in range(1, ancho - 1):
        valores = []
        for di in range(-1, 2):
            for dj in range(-1, 2):
                valores.append(int(imagen[i + di, j + dj]))
        valores.sort()
        resultado[i, j] = valores[rango - 1]

assert resultado.min() >= imagen.min() and resultado.max() <= imagen.max()

assert resultado.shape == imagen.shape and resultado.dtype == imagen.dtype
salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Guardar con Python permite usar rutas con acentos en Windows.
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la imagen de salida")
(salida / "Carro_orden_rango.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_orden_rango.png")

print("Rango elegido (de 1 a 9):", rango)
