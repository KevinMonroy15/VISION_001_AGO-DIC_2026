# AF3 - Poligonos

Entradas: Tapete.png y Fresa.jpg. Se representan contornos mediante poligonos. En la fresa se aproximan semillas, hojas y otras regiones; no se afirma que esos objetos sean poligonos exactos.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python -B poligonos.py
    uv run --with opencv-python python -B poligonos.py Fresa.jpg --salida resultados/Fresa

Alternativa: python -m pip install -r requirements.txt y python -B poligonos.py. Conservar ../utilidades.py.

## Metodo

1. Reducir proporcionalmente a lado mayor de 960 pixeles y convertir a grises.
2. Suavizar con Gauss 3 x 3 y obtener una mascara con umbral adaptativo gaussiano inverso, bloque 31 y constante 7.
3. Extraer contornos de regiones. Se consideran externos e internos, por lo que dos fronteras de una franja pueden producir dos poligonos.
4. Descartar areas menores que 60 pixeles cuadrados y mayores que el 40 % de la imagen.
5. Dividir cada contorno cerrado en dos cadenas y simplificarlas mediante Douglas-Peucker: conservar el punto mas alejado del segmento entre extremos si supera la tolerancia, y repetir en los subtramos. El algoritmo esta escrito con una pila, sin approxPolyDP.
6. Unir las cadenas, aceptar de 3 a 12 vertices y conservar hasta 200 contornos por area.

La tolerancia es max(1 pixel, 0.02*perimetro) y puede cambiarse con --tolerancia. --area-min cambia el filtro de area.

## Salidas

Cada carpeta resultados/Tapete o resultados/Fresa contiene entrada.png, mascara_binaria.png, detecciones.png, detecciones.csv y reporte.json. El CSV registra identificador, lados, area del contorno original y vertices x,y en orden. Las coordenadas corresponden a entrada.png.

Resultados incluidos: 103 aproximaciones en el tapete y 122 en la fresa.

## Alcance

Es aproximacion poligonal de contornos, no clasificacion infalible de figuras. Curvas tambien se aproximan con segmentos; el numero de lados depende de la tolerancia. Reflejos, texto y sombras pueden producir regiones adicionales. No se cuentan exclusivamente semillas ni motivos completos del tapete.

## Referencias

Davies, Computer Vision, 5a ed., capitulos 8 y 9: analisis de formas y contornos. La simplificacion Douglas-Peucker es la eleccion de implementacion para representar esos contornos, no un metodo confirmado por el profesor. Si el encargo requiere un reconocimiento especifico de triangulos/cuadrados, hay que definir sus criterios adicionales.
