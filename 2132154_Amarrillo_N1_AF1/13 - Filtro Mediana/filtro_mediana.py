"""Actividad 13: mediana 3 x 3 y variante de clase."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
ruta = carpeta.parent / "04 - Escala Grises" / "resultados" / "Carro_grises.png"
imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
if imagen is None:
    raise FileNotFoundError(f"No se pudo leer la escala de grises: {ruta}")

alto, ancho = imagen.shape

resultado = imagen.copy()
conservador = imagen.copy()

# Conservar el borde de un pixel: no tiene vecindad 3 x 3 completa.
for i in range(1, alto - 1):
    for j in range(1, ancho - 1):
        valores = []
        vecinos = []
        for di in range(-1, 2):
            for dj in range(-1, 2):
                valor = int(imagen[i + di, j + dj])
                valores.append(valor)
                if di != 0 or dj != 0:
                    vecinos.append(valor)
        valores.sort()
        resultado[i, j] = valores[4]
        # La diapositiva 49 limita el centro al intervalo de sus ocho vecinos.
        centro = int(imagen[i, j])
        conservador[i, j] = min(max(centro, min(vecinos)), max(vecinos))

assert resultado.min() >= imagen.min() and resultado.max() <= imagen.max()

assert resultado.shape == imagen.shape and resultado.dtype == imagen.dtype
salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
# Guardar con Python permite usar rutas con acentos en Windows.
correcto, png = cv2.imencode(".png", resultado)
if not correcto:
    raise OSError("No se pudo codificar la imagen de salida")
(salida / "Carro_mediana.png").write_bytes(png.tobytes())
print("Entrada:", ruta)
print("Dimensiones:", resultado.shape)
print("Salida:", salida / "Carro_mediana.png")

correcto, png = cv2.imencode(".png", conservador)
if not correcto:
    raise OSError("No se pudo codificar la variante de clase")
(salida / "Carro_mediana_variante_clase.png").write_bytes(png.tobytes())
print("Mediana: quinto valor de los nueve ordenados")
print("Variante de clase: limitar el centro entre el minimo y maximo de sus vecinos")
