"""Actividad 06: copiar una imagen pixel por pixel."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de escala de grises: {ruta}")

alto, ancho = imagen.shape
# Crear otra matriz, inicialmente en ceros, para recibir los pixeles.
copia = imagen * 0

for i in range(alto):
    for j in range(ancho):
        copia[i, j] = imagen[i, j]

assert copia.shape == imagen.shape and (copia == imagen).all()

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
if not cv2.imwrite(str(salida / "Carro_copiado.png"), copia):
    raise OSError("No se pudo guardar la imagen copiada")

print("Entrada:", ruta)
print("Formula: copia[i, j] = imagen[i, j]")
print("Dimensiones:", copia.shape)
print("Pixel central original:", imagen[alto // 2, ancho // 2])
print("Pixel central copiado:", copia[alto // 2, ancho // 2])
print("Imagen guardada en:", salida / "Carro_copiado.png")
