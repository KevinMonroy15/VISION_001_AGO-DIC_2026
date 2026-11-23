# AF3 - Elipses

Entrada: Espacio.png. La implementacion ajusta una conica a contornos de borde y comprueba si corresponde a una elipse.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python -B elipses.py
    uv run --with opencv-python python -B elipses.py otra_imagen.png --error 0.12 --salida resultados/otra

Alternativa: python -m pip install -r requirements.txt y python -B elipses.py. Conservar ../utilidades.py.

## Metodo

Se reduce la imagen proporcionalmente a un lado mayor de 960 pixeles. Gauss 5 x 5 y Canny 60/120 preparan la imagen binaria. Se extraen contornos con al menos 40 puntos.

Para cada contorno se normalizan las coordenadas y se ajusta:

    A*x^2 + B*x*y + C*y^2 + D*x + E*y + F = 0

La matriz [x^2, x*y, y^2, x, y, 1] se resuelve por SVD tomando el vector de menor valor singular. Se exige que la matriz cuadratica sea definida, se calcula el centro resolviendo su gradiente cero y se obtienen ejes y angulo por autovalores/autovectores. No se llama a fitEllipse.

Se descartan conicas que no producen semiejes reales positivos. Se exigen semieje mayor de al menos 25 pixeles, menor de al menos 8, relacion menor/mayor de 0.12 a 0.95, centro dentro de la imagen y cobertura angular minima del 55 % en 36 sectores. El error es la media de abs(sqrt((u/a)^2+(v/b)^2)-1), limitada por --error. Se suprimen duplicados y se conservan hasta 30.

## Salidas

entrada.png, bordes_binarios.png, detecciones.png, detecciones.csv y reporte.json. El CSV guarda centro, semiejes (no diametros), angulo en grados, error relativo y cobertura. Las coordenadas corresponden a entrada.png; x crece a la derecha e y hacia abajo.

## Resultado y limites

En la imagen asignada se acepta una elipse en el contorno central. Los anillos exteriores son suaves, incompletos y mezclados con otros contornos: no se han detectado de forma fiable. No se dibujan elipses manualmente para completar ese resultado.

El ajuste algebraico es sensible al ruido y al tramo visible. --error=0.12 permite cierta desviacion; no es una probabilidad ni una medicion de exactitud. No se garantiza detectar todas las elipses.

## Referencias y alcance

Davies, Computer Vision, 5a ed., seccion 10.9.3, pp. 287-288: representacion cuadratica, parametros y ajuste a puntos de borde.

La presentacion Vision-Computacional-CE.pdf tambien expone biseccion del diametro, Tsuji-Matsumoto y cuerda-tangente. Este programa es una alternativa de ajuste de conicas; no implementa ni afirma reproducir esos tres metodos. Si el profesor exige uno de ellos, esta actividad requiere adaptacion.
