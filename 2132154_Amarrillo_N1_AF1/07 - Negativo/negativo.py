"""Actividad 07: negativo de una imagen en escala de grises."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de escala de grises: {ruta}")

alto, ancho = imagen.shape
negativo = imagen * 0

for i in range(alto):
    for j in range(ancho):
        negativo[i, j] = 255 - int(imagen[i, j])

assert negativo.shape == imagen.shape and (255 - negativo == imagen).all()

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
if not cv2.imwrite(str(salida / "Carro_negativo.png"), negativo):
    raise OSError("No se pudo guardar la imagen negativa")

print("Entrada:", ruta)
print("Formula: negativo[i, j] = 255 - imagen[i, j]")
print("Dimensiones:", negativo.shape)
print("Pixel central original:", imagen[alto // 2, ancho // 2])
print("Pixel central negativo:", negativo[alto // 2, ancho // 2])
print("Imagen guardada en:", salida / "Carro_negativo.png")
