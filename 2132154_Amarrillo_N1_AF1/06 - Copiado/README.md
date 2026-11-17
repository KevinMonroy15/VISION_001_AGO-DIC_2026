# Actividad 06: Copiado

Copiar los componentes de una imagen de un espacio a otro, como indica la pagina 34 de la presentacion VC AD26 UT1, 2.

## Formula

copia[i, j] = imagen[i, j]

El programa lee la imagen en escala de grises de la actividad 04. Crea otra matriz con ceros mediante imagen * 0 y recorre las filas y columnas con dos ciclos para copiar cada pixel. La matriz destino es independiente de la original.

La salida debe verse igual que la entrada: conserva sus dimensiones e intensidades. Se guarda en PNG para evitar perdida de valores por compresion JPEG.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python copiado.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python copiado.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png. Ejecuta primero la actividad 04 si no existe.
- Salida: resultados/Carro_copiado.png.

El archivo original se conserva. Cada ejecucion reemplaza la salida. Una comprobacion dentro del programa verifica que la copia tenga las mismas dimensiones y valores que la entrada.

Solo se importa cv2 y Path de la biblioteca estandar. OpenCV utiliza NumPy internamente, pero el programa no lo importa directamente.
