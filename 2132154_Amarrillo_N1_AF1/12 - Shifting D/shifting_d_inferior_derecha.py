"""Simulacion de iluminacion desde inferior derecha a superior izquierda."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la imagen de escala de grises: {ruta}")

minimo = 0.35
if not 0 <= minimo <= 1:
    raise ValueError("El factor minimo debe estar entre 0 y 1")

alto, ancho = imagen.shape
resultado = imagen * 0

# Aproximacion visual: una rampa de luz, no reconstruccion 3D ni formula confirmada de clase.
for i in range(alto):
    for j in range(ancho):
        posicion = (alto - 1 - i + ancho - 1 - j) / max(alto + ancho - 2, 1)
        factor = 1 - (1 - minimo) * posicion
        resultado[i, j] = round(int(imagen[i, j]) * factor)

assert resultado.shape == imagen.shape and (resultado <= imagen).all()

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la iluminacion")
(salida / "Carro_shifting_d_inferior_derecha.png").write_bytes(png.tobytes())

print("Entrada:", ruta)
print("Direccion: inferior derecha a superior izquierda")
print("Formula: salida[i, j] = round(imagen[i, j] * factor)")
print("Factor: de 1 a", minimo)
print("Dimensiones:", resultado.shape)
print("Imagen guardada en:", salida / "Carro_shifting_d_inferior_derecha.png")
