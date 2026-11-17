"""Actividad 09: reduccion de contraste en escala de grises."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de escala de grises: {ruta}")

gamma = 0.5
if not 0 < gamma < 1:
    raise ValueError("Gamma debe ser mayor que 0 y menor que 1")
# Mantener el gris 128 fijo al cambiar el contraste.
beta = 128 * (1 - gamma)

alto, ancho = imagen.shape
resultado = imagen * 0

for i in range(alto):
    for j in range(ancho):
        pixel = int(imagen[i, j])
        valor = round(gamma * pixel + beta)
        resultado[i, j] = min(max(valor, 0), 255)

assert resultado.shape == imagen.shape
assert round(gamma * 128 + beta) == 128

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Python guarda en rutas con acentos que imwrite no admite en este entorno.
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la imagen con contraste reducido")
(salida / "Carro_contraste_reducido.png").write_bytes(png.tobytes())

print("Entrada:", ruta)
print("Formula: salida = min(max(round(gamma * pixel + beta), 0), 255)")
print("Gamma:", gamma, "Beta:", beta)
print("Dimensiones:", resultado.shape)
print("Pixel central original:", imagen[alto // 2, ancho // 2])
print("Pixel central con reduccion:", resultado[alto // 2, ancho // 2])
print("Imagen guardada en:", salida / "Carro_contraste_reducido.png")
