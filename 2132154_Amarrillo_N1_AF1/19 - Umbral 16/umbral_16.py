"""Actividad 19: umbralizacion en 16 niveles."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la escala de grises: {ruta}")

alto, ancho = imagen.shape

niveles = 16
paso = 256 // niveles
resultado = imagen * 0
for i in range(alto):
    for j in range(ancho):
        grupo = int(imagen[i, j]) // paso
        resultado[i, j] = round(grupo * 255 / (niveles - 1))

permitidos = [round(k * 255 / (niveles - 1)) for k in range(niveles)]
assert all(int(valor) in permitidos for valor in set(resultado.ravel()))

assert resultado.shape == imagen.shape and resultado.dtype == imagen.dtype
salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Guardar con Python permite usar rutas con acentos en Windows.
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la imagen de salida")
(salida / "Carro_umbral_16.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_umbral_16.png")

print("Cortes (el valor del corte pertenece al siguiente intervalo):",
      [k * paso for k in range(1, niveles)])
print("Niveles de salida:", permitidos)
