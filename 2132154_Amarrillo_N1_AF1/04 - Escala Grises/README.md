# Actividad 04: Escala de grises

## Ejecutar

Desde esta carpeta:

```powershell
uv run --with opencv-python escala_grises.py
```

O con Python y OpenCV instalado:

```powershell
python -m pip install -r requirements.txt
python escala_grises.py
```

## Formula de clase

La pagina 29 de la presentacion VC AD26 UT1, 2 indica:

EG = fr * R + fv * V + fa * A

fr + fv + fa = 1

La presentacion no fija valores para las fracciones. En este programa elegimos rojo = 0.299, verde = 0.587 y azul = 0.114. Suman 1.

OpenCV lee Carro.jpeg en orden BGR: azul, verde y rojo. Dos ciclos recorren filas y columnas. Para cada pixel se calcula la formula y se redondea al entero mas cercano. No se utiliza cvtColor: la operacion queda escrita directamente para poder explicarla.

La matriz de grises tiene un valor por pixel, desde 0 (negro) hasta 255 (blanco). Conserva el alto y ancho originales. Se copia un canal para reservar la matriz y luego se reemplazan todos sus valores con la formula.

## Resultados

- resultados/Carro_grises.png: imagen en escala de grises.
- resultados/matriz_EG.txt: matriz completa, una linea por fila.

La consola muestra las fracciones, las dimensiones y una muestra de 5 x 5. Cada ejecucion reemplaza los resultados.

Solo se importa OpenCV y Path de la biblioteca estandar para ubicar los archivos. No se importa NumPy directamente; OpenCV lo utiliza internamente. El recorrido pixel por pixel es mas lento que cvtColor, pero muestra el calculo de clase. Algunos valores pueden diferir en una unidad respecto a cvtColor por su redondeo interno.
