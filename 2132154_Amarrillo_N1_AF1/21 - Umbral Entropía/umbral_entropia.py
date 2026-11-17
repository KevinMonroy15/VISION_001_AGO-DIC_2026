"""Actividad 21: umbral por maxima entropia de Kapur."""
from pathlib import Path
import cv2
from math import log

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la escala de grises: {ruta}")

alto, ancho = imagen.shape

histograma = [0] * 256
for i in range(alto):
    for j in range(ancho):
        histograma[int(imagen[i, j])] += 1
total = alto * ancho
assert sum(histograma) == total
ocupados = [g for g in range(256) if histograma[g] > 0]
umbral = ocupados[0]

mejor = -1.0
for t in range(255):
    cantidad_0 = sum(histograma[:t + 1])
    cantidad_1 = total - cantidad_0
    if cantidad_0 == 0 or cantidad_1 == 0:
        continue
    entropia_0 = 0.0
    entropia_1 = 0.0
    for g in range(256):
        if histograma[g] == 0:
            continue
        if g <= t:
            p = histograma[g] / cantidad_0
            entropia_0 -= p * log(p)
        else:
            p = histograma[g] / cantidad_1
            entropia_1 -= p * log(p)
    puntuacion = entropia_0 + entropia_1
    if puntuacion > mejor:
        mejor = puntuacion
        umbral = t

print("Criterio: maximizar H0 + H1, con H = -sum(p * log(p))")

resultado = imagen * 0
for i in range(alto):
    for j in range(ancho):
        if int(imagen[i, j]) > umbral:
            resultado[i, j] = 255
        else:
            resultado[i, j] = 0

assert ((resultado == 0) | (resultado == 255)).all()
print("Umbral elegido:", umbral)

assert resultado.shape == imagen.shape and resultado.dtype == imagen.dtype
salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Guardar con Python permite usar rutas con acentos en Windows.
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la imagen de salida")
(salida / "Carro_umbral_entropia.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_umbral_entropia.png")

with (salida / "histograma.txt").open("w", encoding="utf-8") as archivo:
    archivo.write("intensidad frecuencia\n")
    for g in range(256):
        archivo.write(f"{g} {histograma[g]}\n")
(salida / "umbral.txt").write_text(
    f"Umbral: {umbral}\nRegla: pixel > umbral produce 255; el resto produce 0.\n",
    encoding="utf-8",
)
