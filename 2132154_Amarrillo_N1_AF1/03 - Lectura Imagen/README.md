# Actividad 03: Lectura de imagen con OpenCV

El programa utiliza OpenCV para leer la imagen y separar sus canales. No importa Pillow ni NumPy. OpenCV utiliza matrices de NumPy internamente y lo instala como dependencia.

## Ejecutar desde esta carpeta

```powershell
python -m pip install -r requirements.txt
python lectura_imagen.py
```

Con uv:

```powershell
uv run --with opencv-python lectura_imagen.py
```

## Funcionamiento

1. `cv2.imread()` lee `Carro.jpeg` a su tamaño original en orden BGR (azul, verde, rojo).
2. `matriz_b, matriz_g, matriz_r = cv2.split(imagen)` obtiene las matrices de los tres canales.
3. `cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)` convierte a RGB para mostrar los valores de cada píxel en orden rojo, verde y azul.
4. Las funciones de archivos de Python guardan las matrices completas en `resultados/matriz_R.txt`, `resultados/matriz_G.txt` y `resultados/matriz_B.txt`. Cada ejecución actualiza esos archivos.

Cada matriz de canal tiene forma `(alto, ancho)` e intensidades enteras de 0 a 255. La matriz RGB tiene forma `(alto, ancho, 3)`. Los índices comienzan en cero: `[0, 0]` es la esquina superior izquierda. En RGB, `[0, 0, 0]` es negro y `[255, 255, 255]` es blanco.

La consola muestra una muestra de 5 por 5 de la esquina superior izquierda de cada canal. Esa zona de la imagen es blanca; los archivos de texto contienen todos los píxeles del carro y del fondo.
