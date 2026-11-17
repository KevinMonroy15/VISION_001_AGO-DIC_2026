# Actividad 07: Negativo

El negativo invierte las intensidades de la imagen en escala de grises: los tonos claros pasan a oscuros y los oscuros a claros.

## Formula

negativo[i, j] = 255 - imagen[i, j]

Se usa 255 porque la imagen tiene intensidades de 8 bits, entre 0 y 255. Por ejemplo: 0 pasa a 255, 255 a 0 y 128 a 127.

El programa lee la escala de grises de la actividad 04 con OpenCV. Crea otra matriz y recorre las filas y columnas con dos ciclos para aplicar la formula a cada pixel.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python negativo.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python negativo.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png. Ejecuta primero la actividad 04 si no existe.
- Salida: resultados/Carro_negativo.png.

El archivo original se conserva. Cada ejecucion reemplaza la salida. La consola muestra la formula, las dimensiones y un pixel antes y despues.

Una comprobacion dentro del programa verifica las dimensiones y que invertir nuevamente el negativo recupere la imagen original. Se guarda en PNG para conservar los valores de los pixeles.

Solo se importa cv2 y Path de la biblioteca estandar. OpenCV utiliza NumPy internamente, pero el programa no lo importa directamente.
