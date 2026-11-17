"""Actividad 05: aclarar la imagen en escala de grises."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de escala de grises: {ruta}")

aumento = 40
if not isinstance(aumento, int) or not 0 <= aumento <= 255:
    raise ValueError("El aumento debe ser un entero entre 0 y 255")

alto, ancho = imagen.shape
aclarada = imagen.copy()

# Convertir a int evita el desbordamiento al sumar sobre un pixel de 8 bits.
for i in range(alto):
    for j in range(ancho):
        aclarada[i, j] = min(int(imagen[i, j]) + aumento, 255)

assert aclarada.shape == imagen.shape and (aclarada >= imagen).all()

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
if not cv2.imwrite(str(salida / "Carro_aclarado.png"), aclarada):
    raise OSError("No se pudo guardar la imagen aclarada")

print("Entrada:", ruta)
print("Formula: salida[i, j] = min(entrada[i, j] + aumento, 255)")
print("Aumento:", aumento)
print("Dimensiones:", aclarada.shape)
print("Pixel central original (gris):", imagen[alto // 2, ancho // 2])
print("Pixel central aclarado (gris):", aclarada[alto // 2, ancho // 2])
print("Imagen guardada en:", salida / "Carro_aclarado.png")
