# Actividad 05: Aclarado

Esta version aclara el carro en escala de grises conservando su contenido, segun el resultado solicitado. Aplica un aumento de brillo; difiere de fijar todos los pixeles a un nivel constante como indica la pagina 34 de la presentacion.

## Formula

salida[i, j] = min(entrada[i, j] + aumento, 255)

El programa lee directamente resultados/Carro_grises.png de la actividad 04 con cv2.IMREAD_GRAYSCALE. Recorre las filas y columnas con dos ciclos y suma 40 a cada pixel. Convierte el valor a int antes de sumar para evitar desbordamientos y limita el resultado a 255.

Se eligio aumento = 40. Por ejemplo: 0 pasa a 40, 128 a 168 y 240 a 255. Un aumento menor aclara menos; 0 conserva la imagen. Los valores que alcanzan 255 quedan blancos y pierden detalle en esas zonas.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python aclarado.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python aclarado.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png. Ejecuta primero la actividad 04 si no existe.
- Salida: resultados/Carro_aclarado.png, con las dimensiones originales.

El archivo original se conserva. Cada ejecucion reemplaza la imagen de salida. La consola muestra la formula, el aumento y un pixel antes y despues. Una comprobacion dentro del programa verifica las dimensiones y que ningun pixel se oscurezca.

Solo se importa cv2 y Path de la biblioteca estandar. OpenCV utiliza NumPy internamente, pero el programa no lo importa directamente.
