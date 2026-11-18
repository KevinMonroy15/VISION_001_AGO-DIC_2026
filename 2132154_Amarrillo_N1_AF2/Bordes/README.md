# AF2 - Bordes

Usa la matriz de regiones generada por Vecindarios. Un pixel es borde si cualquiera de sus ocho vecinos validos (arriba, abajo, izquierda, derecha o diagonales) tiene otro identificador de region.

Se marcan ambos lados del contacto. El exterior de la imagen no se considera otra region. Una imagen con una sola region no tiene bordes internos. Se comparan identificadores, no intensidades ni colores.

## Ejecutar

Primero ejecutar vecindarios.py en la carpeta Vecindarios. Despues, desde esta carpeta:

    uv run --with opencv-python python bordes.py

Tambien se puede pasar otra matriz generada por Vecindarios:

    uv run --with opencv-python python bordes.py ruta/a/etiquetas.npz

Alternativa: instalar con python -m pip install -r requirements.txt y ejecutar python bordes.py.

## Entrada y salidas

Entrada predeterminada: ../Vecindarios/resultados/etiquetas.npz. Contiene los identificadores y el umbral utilizado, que normalmente es 10.

- resultados/bordes.png: blanco (255) para bordes y negro (0) para los demas pixeles.
- resultados/reporte.txt: origen de las etiquetas, umbral y cantidad de pixeles de borde.

Cada ejecucion reemplaza las salidas. Al cambiar la imagen o el umbral hay que ejecutar primero Vecindarios y despues Bordes. No modifica las etiquetas originales. NumPy compara las ocho direcciones y OpenCV codifica el PNG.

Los resultados anteriores basados en mascaras de gradiente se sustituyeron por esta definicion de borde entre regiones.

## Imagen del bosque

Desde esta carpeta, despues de procesar Bosque.jpg con Vecindarios:

    uv run --with opencv-python python bordes.py ../Vecindarios/resultados/Bosque/etiquetas.npz --salida resultados/Bosque

La opcion --salida conserva los resultados anteriores. Se obtuvieron 2047850 pixeles de borde sobre 2304000 pixeles (88.88%). El blanco denso refleja la gran cantidad de regiones pequenas con umbral 10.
