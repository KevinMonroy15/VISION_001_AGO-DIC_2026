"""Actividad 20: seleccion de umbral por varianza entre clases (Otsu)."""
from pathlib import Path
import cv2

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

suma_total = sum(g * histograma[g] for g in range(256))
cantidad_0 = 0
suma_0 = 0
mejor = -1.0

for t in range(255):
    cantidad_0 += histograma[t]
    suma_0 += t * histograma[t]
    cantidad_1 = total - cantidad_0
    if cantidad_0 == 0 or cantidad_1 == 0:
        continue
    media_0 = suma_0 / cantidad_0
    media_1 = (suma_total - suma_0) / cantidad_1
    peso_0 = cantidad_0 / total
    peso_1 = cantidad_1 / total
    varianza = peso_0 * peso_1 * (media_0 - media_1) ** 2
    if varianza > mejor:
        mejor = varianza
        umbral = t

print("Criterio: maximizar w0 * w1 * (media0 - media1)^2")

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
(salida / "Carro_umbral_varianza.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_umbral_varianza.png")

with (salida / "histograma.txt").open("w", encoding="utf-8") as archivo:
    archivo.write("intensidad frecuencia\n")
    for g in range(256):
        archivo.write(f"{g} {histograma[g]}\n")
(salida / "umbral.txt").write_text(
    f"Umbral: {umbral}\nRegla: pixel > umbral produce 255; el resto produce 0.\n",
    encoding="utf-8",
)
