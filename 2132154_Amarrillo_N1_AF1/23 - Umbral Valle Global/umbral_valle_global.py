"""Actividad 23: aproximacion de valle global de la diapositiva."""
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

mejor = 0.0
candidatos = []
for t in range(ocupados[0] + 1, ocupados[-1]):
    pico_izquierdo = max(histograma[:t])
    pico_derecho = max(histograma[t + 1:])
    descenso_izquierdo = max(pico_izquierdo - histograma[t], 0)
    descenso_derecho = max(pico_derecho - histograma[t], 0)
    puntuacion = (descenso_izquierdo + descenso_derecho) / 2
    if puntuacion > mejor:
        mejor = puntuacion
        candidatos = [t]
    elif puntuacion == mejor and puntuacion > 0:
        candidatos.append(t)

if candidatos:
    # Desempatar con un candidato central, sin inventar un valor fuera del maximo.
    umbral = candidatos[len(candidatos) // 2]
elif len(ocupados) > 1:
    umbral = (ocupados[0] + ocupados[-1]) // 2
    print("Sin valle positivo: se usa el punto medio del intervalo ocupado")

print("Criterio de clase: F(T) = (max(izquierda-h[T],0) + max(derecha-h[T],0)) / 2")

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
(salida / "Carro_umbral_valle_global.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_umbral_valle_global.png")

with (salida / "histograma.txt").open("w", encoding="utf-8") as archivo:
    archivo.write("intensidad frecuencia\n")
    for g in range(256):
        archivo.write(f"{g} {histograma[g]}\n")
(salida / "umbral.txt").write_text(
    f"Umbral: {umbral}\nRegla: pixel > umbral produce 255; el resto produce 0.\n",
    encoding="utf-8",
)
