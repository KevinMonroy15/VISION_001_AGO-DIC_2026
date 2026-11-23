# AF3 - Lineas rectas

La actividad P06 pide obtener una imagen binaria de borde/no borde y aplicar RANSAC y la transformada de Hough. Este programa realiza ambos metodos sobre el carro y el bosque, guardando sus detecciones por separado.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python -B lineas_rectas.py Carro.jpeg --salida resultados/Carro
    uv run --with opencv-python python -B lineas_rectas.py Bosque.jpg --salida resultados/Bosque

Alternativa con Python instalado:

    python -m pip install -r requirements.txt
    python -B lineas_rectas.py Carro.jpeg --salida resultados/Carro

El parametro -B evita crear __pycache__. No se necesitan archivos de AF1 o AF2: ambas entradas estan incluidas.

## Procedimiento y fundamentos

1. Leer la imagen y reducirla proporcionalmente a un lado mayor de 960 pixeles si excede ese tamano. No modificar la entrada original.
2. Convertir a grises, suavizar con Gauss 5 x 5 (sigma 1.2) y obtener bordes con Canny (80, 160; magnitud L2). Blanco 255 representa borde; negro 0 representa no borde.
3. Calcular la direccion del gradiente con Sobel para comprobar que los puntos apoyen la orientacion de la recta, con tolerancia de 20 grados. Esto reduce alineaciones accidentales entre hojas.
4. Hough: cada punto de borde vota por rectas compatibles con su orientacion, usando rho = x cos(theta) + y sin(theta). La matriz usa theta de 0 a 179 grados, paso de un grado, y rho entero con signo. Esta forma permite representar rectas verticales. Extraer picos con al menos 60 votos y suprimir picos proximos.
5. RANSAC: escoger dos puntos aleatorios, construir una recta y contar el consenso a distancia perpendicular maxima de 1.5 pixeles, comprobando tambien la orientacion. Conservar la mejor hipotesis de 600 intentos, reajustarla por minimos cuadrados ortogonales (SVD) y retirar su consenso para buscar otras. Semilla aleatoria 42 para reproducibilidad.
6. En ambos metodos proyectar el apoyo sobre la recta, separar grupos con huecos mayores que 5 pixeles y conservar el segmento continuo mas largo de al menos 60 pixeles y cobertura longitudinal de 65 %. Evitar segmentos casi duplicados. Dibujar los segmentos y numerarlos.

Los algoritmos de Hough y RANSAC estan escritos en el programa: no se llama a HoughLines, HoughLinesP ni a un detector RANSAC externo. OpenCV realiza el preprocesamiento, lectura y dibujo. NumPy realiza los calculos numericos, el acumulador y el ajuste SVD.

La imagen binaria se genera para AF3. No se reutiliza la frontera de regiones de AF2: en el bosque aquella marcaba casi el 89 % de los pixeles, lo cual produce demasiadas alineaciones accidentales para esta tarea.

## Entradas y salidas

Cada carpeta de resultados contiene:

- entrada.png: imagen procesada, antes de dibujar.
- bordes_binarios.png: borde/no borde, valores 0 y 255.
- hough.png y ransac.png: segmentos rojos con sus identificadores.
- hough.csv y ransac.csv: extremos, longitud, puntos de apoyo, cobertura y votos.
- acumulador_hough.png: visualizacion logaritmica de los votos; columna = theta, fila = rho + diagonal.
- reporte.json: dimensiones, parametros y cantidades detectadas.

Las coordenadas del CSV corresponden a entrada.png, no a la resolucion original. x es columna e y es fila, con origen superior izquierdo. Los votos de Hough son votos del acumulador; en RANSAC son el consenso sobre la muestra durante la seleccion de hipotesis, por lo que no son directamente comparables. El apoyo cuenta puntos en el segmento final.

Cada ejecucion reemplaza los resultados de la carpeta indicada.

## Parametros ajustables

    python -B lineas_rectas.py Bosque.jpg --votos 80 --longitud 100 --max-lineas 20 --salida resultados/Bosque

--votos afecta Hough; --longitud y --max-lineas afectan ambos metodos. Las longitudes y distancias se expresan en pixeles de la imagen procesada.

## Resultados incluidos

| Imagen | Hough | RANSAC |
| --- | ---: | ---: |
| Carro | 13 segmentos | 20 segmentos |
| Bosque | 18 segmentos | 9 segmentos |

Son detecciones del algoritmo, no cantidades reales de objetos ni una medicion de exactitud. RANSAC alcanzo el limite de 20 en el carro: no es un conteo exhaustivo.

## Limites

Los tramos curvos pueden aproximarse por rectas y la textura puede producir falsos positivos. Sombras, interrupciones y umbrales pueden ocultar lineas. Se devuelve solo el segmento continuo mas largo por hipotesis. Hough examina hasta 500 picos; RANSAC usa hasta 6000 puntos para puntuar hipotesis y hasta tres veces max-lineas rondas de extraccion. La comprobacion del segmento usa los puntos de borde disponibles, sin ese muestreo. Retirar consensos puede debilitar otras rectas en sus intersecciones.

La concordancia angular es una restriccion practica adicional; no se afirma que esta implementacion reproduzca todos los detalles de los experimentos del libro.

## Referencias

- Presentacion Vision-Computacional-LR.pdf: RANSAC y transformada de Hough, diapositivas 4-5 y 7-10.
- E. R. Davies, Computer Vision, 5a edicion, 2018: seccion 10.2, parametrizacion normal y acumulacion de votos (pp. 261-264); seccion 10.4, hipotesis, consenso y extraccion sucesiva con RANSAC (pp. 267-269).
- Instruccion P06 compartida en clase: imagen binaria de bordes y aplicacion de ambos metodos.

Las pruebas de desarrollo se conservan fuera de la entrega, en material_apoyo/AF3/test_lineas.py.
