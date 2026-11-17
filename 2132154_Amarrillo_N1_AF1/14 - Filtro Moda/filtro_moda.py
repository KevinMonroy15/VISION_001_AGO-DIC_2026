"""Actividad 14: moda en ventanas 3 x 3."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la escala de grises: {ruta}")

alto, ancho = imagen.shape

resultado = imagen.copy()
for i in range(1, alto - 1):
    for j in range(1, ancho - 1):
        frecuencias = {}
        for di in range(-1, 2):
            for dj in range(-1, 2):
                valor = int(imagen[i + di, j + dj])
                frecuencias[valor] = frecuencias.get(valor, 0) + 1
        mayor = max(frecuencias.values())
        modas = [valor for valor in frecuencias if frecuencias[valor] == mayor]
        centro = int(imagen[i, j])
        # En empates, elegir la moda mas cercana al centro; luego la menor.
        resultado[i, j] = min(modas, key=lambda valor: (abs(valor - centro), valor))

assert resultado.min() >= imagen.min() and resultado.max() <= imagen.max()

assert resultado.shape == imagen.shape and resultado.dtype == imagen.dtype
salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Guardar con Python permite usar rutas con acentos en Windows.
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la imagen de salida")
(salida / "Carro_moda.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_moda.png")

print("Moda: intensidad mas frecuente en la ventana 3 x 3")
