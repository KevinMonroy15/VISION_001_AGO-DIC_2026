"""Actividad 22: umbral por modelos gaussianos de dos clases."""
from pathlib import Path
import cv2
from math import log, ceil, floor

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

# Sin muestras etiquetadas, estimar las clases desde el histograma de la entrada.
if len(ocupados) > 1:
    corte = sum(g * histograma[g] for g in range(256)) / total
    for repeticion in range(256):
        n0 = sum(histograma[g] for g in range(256) if g <= corte)
        n1 = total - n0
        media0 = sum(g * histograma[g] for g in range(256) if g <= corte) / n0
        media1 = sum(g * histograma[g] for g in range(256) if g > corte) / n1
        nuevo = (media0 + media1) / 2
        if int(nuevo) == int(corte):
            break
        corte = nuevo
    else:
        raise RuntimeError("No convergio la estimacion de las dos clases")

    varianza0 = sum(histograma[g] * (g - media0) ** 2
                    for g in range(256) if g <= corte) / n0
    varianza1 = sum(histograma[g] * (g - media1) ** 2
                    for g in range(256) if g > corte) / n1
    # Un piso de una unidad evita una gaussiana de anchura cero.
    varianza0 = max(varianza0, 1.0)
    varianza1 = max(varianza1, 1.0)
    peso0 = n0 / total
    peso1 = n1 / total
    mejor = float("inf")
    for t in range(ceil(media0), floor(media1) + 1):
        # Log de peso * densidad gaussiana; se omite la constante comun.
        logp0 = log(peso0) - 0.5 * log(varianza0) - (t - media0) ** 2 / (2 * varianza0)
        logp1 = log(peso1) - 0.5 * log(varianza1) - (t - media1) ** 2 / (2 * varianza1)
        diferencia = abs(logp0 - logp1)
        if diferencia < mejor:
            mejor = diferencia
            umbral = t
    print("Medias:", media0, media1)
    print("Varianzas usadas:", varianza0, varianza1)
    print("Probabilidades de clase:", peso0, peso1)

print("Criterio: buscar entre las medias la mayor igualdad de P0*p0(T) y P1*p1(T)")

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
(salida / "Carro_umbral_maxima_probabilidad.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_umbral_maxima_probabilidad.png")

with (salida / "histograma.txt").open("w", encoding="utf-8") as archivo:
    archivo.write("intensidad frecuencia\n")
    for g in range(256):
        archivo.write(f"{g} {histograma[g]}\n")
(salida / "umbral.txt").write_text(
    f"Umbral: {umbral}\nRegla: pixel > umbral produce 255; el resto produce 0.\n",
    encoding="utf-8",
)
