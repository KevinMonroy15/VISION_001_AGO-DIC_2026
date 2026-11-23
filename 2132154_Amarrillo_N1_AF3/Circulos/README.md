# AF3 - Circulos mediante Hough

Entrada: Infinity room.jpg. Se buscan manchas aproximadamente circulares, no la forma completa de las calabazas.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python -B circulos.py
    uv run --with opencv-python python -B circulos.py otra_imagen.jpg --radio-min 5 --radio-max 45 --cobertura 0.72 --salida resultados/otra

Alternativa: python -m pip install -r requirements.txt y python -B circulos.py. Conservar ../utilidades.py al entregar AF3.

## Metodo

1. Reducir proporcionalmente a lado mayor de 960 pixeles, convertir a grises y suavizar con Gauss 5 x 5, sigma 1.
2. Obtener bordes finos con Canny 60/120. Canny incluye supresion de no maximos e histeresis para mantener cadenas de borde; no se aplica un cierre que una contornos arbitrariamente.
3. Calcular la direccion del gradiente con Sobel.
4. Para cada punto (x,y) y radio r, votar centros (x,y) +/- r*(nx,ny), donde (nx,ny) es el gradiente unitario. Se prueban radios enteros.
5. Agrupar votos en ventanas 3 x 3, encontrar maximos locales y refinar el centro con el promedio ponderado del grupo.
6. Verificar 120 posiciones sobre la circunferencia: al menos el 72 % deben quedar a no mas de 1.5 pixeles de un borde. Suprimir candidatos casi duplicados.

La votacion de Hough esta implementada explicitamente, sin HoughCircles. OpenCV se utiliza para preprocesamiento, operaciones locales y dibujo; NumPy acumula votos. Se conserva el maximo de votos entre radios para visualizar centros.

## Salidas

resultados/ incluye entrada.png, bordes_binarios.png, votos_centros.png, detecciones.png, detecciones.csv y reporte.json. Los centros se marcan verdes y las circunferencias rojas. El CSV guarda centro, radio, cobertura y votos.

Todas las medidas se refieren a entrada.png, con origen superior izquierdo. Se conservan las entradas originales. Cada ejecucion reemplaza la carpeta de salida seleccionada.

## Limites

Maximo 200 detecciones; el resultado incluido alcanza ese limite y no es un conteo exhaustivo. Se omiten radios fuera del intervalo y circunferencias que salen del marco. La perspectiva transforma circulos en elipses: las manchas alargadas pueden no detectarse. La textura puede originar falsos positivos. Cobertura mide apoyo de bordes, no probabilidad de acierto.

## Referencias

Presentacion Vision-Computacional-CE.pdf, diapositiva 2: bordes, centros candidatos, agrupamiento y promedio de centros. Davies, Computer Vision, 5a ed., capitulo 10, secciones 10.6-10.8: esquemas de Hough para circulos y radio desconocido. Los umbrales y limites de esta implementacion son decisiones practicas, no parametros obligatorios del libro.
