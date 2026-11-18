# AF2 - Vecindarios

Segmenta la imagen en regiones conectadas con ocho vecinos. El primer pixel de cada region es la referencia fija. El umbral predeterminado es 10: una semilla de intensidad 185 admite valores entre 175 y 195, incluidos los limites.

## Procedimiento

1. Buscar el primer pixel sin asignar, por filas de arriba abajo y de izquierda a derecha.
2. Usarlo como semilla de una region nueva.
3. Examinar el candidato habilitado con menor fila y luego menor columna.
4. Si su intensidad esta dentro del rango de la semilla, asignarlo a la region y habilitar sus ocho vecinos sin asignar.
5. Si queda fuera, rechazarlo para esta region: no habilita otros pixeles, pero podra pertenecer a una region posterior.
6. Agotar los candidatos antes de empezar otra region.

Habilitado y perteneciente son estados diferentes. Cada candidato se revisa una sola vez por region; una nueva region permite reconsiderarlo con otra referencia. Los colores se aplican despues de segmentar y nunca intervienen en las comparaciones.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python vecindarios.py
    uv run --with opencv-python python vecindarios.py otra_imagen.png --umbral 10

Alternativa: instalar con python -m pip install -r requirements.txt y ejecutar python vecindarios.py.

La entrada predeterminada es Carro_grises.png, copiada de AF1. Otra imagen se convierte a grises al leerla. El umbral debe ser un entero entre 0 y 255.

## Resultados

- resultados/vecindarios.png: un color RGB distinto por region.
- resultados/regiones.csv: identificador, fila y columna de la semilla, intensidad fija y numero de pixeles.
- resultados/etiquetas.npz: matriz de identificadores y umbral, utilizada por Bordes.
- resultados/reporte.txt: total de regiones, dimensiones y pixeles asignados.

Coordenadas en base cero. Se incluye toda la imagen, tambien el fondo; el numero de regiones no equivale necesariamente al numero de objetos. El orden de semillas puede influir en la segmentacion con referencia fija. Los colores son distintos numericamente, aunque algunos pueden verse parecidos si hay muchas regiones.

Cada ejecucion reemplaza las salidas y conserva la imagen original. Despues de cambiar el umbral, ejecutar otra vez Bordes para actualizar sus resultados. El crecimiento esta programado explicitamente; OpenCV solo lee y codifica imagenes.


## Imagen del bosque

Desde esta carpeta:

    uv run --with opencv-python python vecindarios.py Bosque.jpg --umbral 10 --salida resultados/Bosque

La opcion --salida permite conservar los resultados de otras imagenes. Para Bosque.jpg (1920 x 1200) se obtuvieron 477619 regiones con umbral 10, sin suavizado ni eliminacion de regiones pequenas.
