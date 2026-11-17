"""Actividad 04: conversion RGB a escala de grises."""
from pathlib import Path
import cv2

carpeta = Path(__file__).resolve().parent
imagen = cv2.imread(str(carpeta / "Carro.jpeg"))
if imagen is None:
    raise FileNotFoundError("No se pudo leer Carro.jpeg")

# Fracciones elegidas: rojo 29.9%, verde 58.7%, azul 11.4%.
fr = 0.299
fv = 0.587
fa = 0.114
assert abs(fr + fv + fa - 1) < 0.000001

alto, ancho, canales = imagen.shape
grises = imagen[:, :, 0].copy()

for i in range(alto):
    for j in range(ancho):
        # OpenCV lee los canales en orden azul, verde, rojo.
        azul = int(imagen[i, j, 0])
        verde = int(imagen[i, j, 1])
        rojo = int(imagen[i, j, 2])
        grises[i, j] = round(fr * rojo + fv * verde + fa * azul)

salida = carpeta / "resultados"
salida.mkdir(exist_ok=True)
if not cv2.imwrite(str(salida / "Carro_grises.png"), grises):
    raise OSError("No se pudo guardar la imagen en escala de grises")

with (salida / "matriz_EG.txt").open("w", encoding="utf-8") as archivo:
    for fila in grises:
        for valor in fila:
            archivo.write(str(int(valor)) + " ")
        archivo.write("\n")

print("EG = 0.299 R + 0.587 V + 0.114 A")
print("Fracciones: rojo =", fr, "verde =", fv, "azul =", fa)
print("Dimensiones de la matriz EG:", grises.shape)
print("Muestra 5 x 5:")
print(grises[:5, :5])
print("Imagen y matriz guardadas en:", salida)
