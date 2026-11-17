"""Actividad 08: reduccion de brillo en escala de grises."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de escala de grises: {ruta}")

beta = 40
if not isinstance(beta, int) or not 0 <= beta <= 255:
    raise ValueError("Beta debe ser un entero entre 0 y 255")

alto, ancho = imagen.shape
reduccion = imagen * 0

for i in range(alto):
    for j in range(ancho):
        # Convertir a int evita desbordamientos al sumar o restar en 8 bits.
        pixel = int(imagen[i, j])
        reduccion[i, j] = max(pixel - beta, 0)

assert reduccion.shape == imagen.shape and (reduccion <= imagen).all()

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Python guarda en rutas con acentos que imwrite no admite en este entorno.
correcto, png = cv2.imencode(".png", reduccion)
if not correcto:
    raise OSError("No se pudo codificar la imagen con brillo reducido")
(salida / "Carro_brillo_reducido.png").write_bytes(png.tobytes())

print("Entrada:", ruta)
print("Formula: max(pixel - beta, 0)")
print("Beta:", beta)
print("Dimensiones:", imagen.shape)
print("Pixel central original:", imagen[alto // 2, ancho // 2])
print("Pixel central con reduccion:", reduccion[alto // 2, ancho // 2])
print("Imagen guardada en:", salida / "Carro_brillo_reducido.png")
